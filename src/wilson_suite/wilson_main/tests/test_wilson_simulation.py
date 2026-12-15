import copy

from dataclasses import dataclass
from functools import partial
from wilson_suite.wilson_derive.term_var_translate import simple_term_axis_translation
from wilson_suite.wilson_main.wilson_simulation import WilsonSimulation, find_rsp_skip_ranges
from wilson_suite.wilson_main.simulation_core import SimulationCore
from wilson_suite.wilson_system.system_data import DataOriginInfo, MolSystemData
from wilson_suite.wilson_utils.paths import SUITE_ROOT
from wilson_suite.wilson_utils.unit_convertor import per_cm_x_fs
from wilson_suite.wilson_experiment.canned_experiments.evv_2scan import evv_2scan_one_magn_xtra_lite
from wilson_suite.wilson_response_evaluate.pipeline import evaluate_response_terms, spectrum_on_grid
from wilson_suite.wilson_response_evaluate.features import amplitude_half_widths
import numpy as np

def test_wilson_simulation():

    # Canned EVV-2-scan experiment
    tot_anharm_limit = 1
    mech_anharm_limit = 1
    el_anharm_limit = 1

    sim_core = SimulationCore(experiment=evv_2scan_one_magn_xtra_lite(), total_anharm_limit=tot_anharm_limit,
                              mech_anharm_limit=mech_anharm_limit, el_anharm_limit=el_anharm_limit)

    data_origin = DataOriginInfo(source_type='gaussian',
                                 base_file_loc=f'{SUITE_ROOT}/data_for_tests/g16_formaldehyde_B3LYPcc_pVQZ.out')

    molsys_data = MolSystemData.from_output_file(data_origin, sim_core.props.names())

    # Other setup parameters
    w_res = 5.0
    st_choice = 'anharmonic'
    ls_param = 5.0
    d_range = 1000
    n_dev_w = 4.0

    wilson_sim = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice=st_choice,
                                  do_integration=False, dynrange=d_range, lineshape_param=ls_param,
                                  n_dev_w_int=n_dev_w, w_resolution=w_res, quiet=True)


    # Pulses should have a reach of 4 frequency-range deviations in each direction, first assert range
    # for pulse 1 (same true for pulse 2)
    p1_reach_w = 4.0 * per_cm_x_fs / wilson_sim.core.experiment.field.signed_pulses[1].dev
    assert round(p1_reach_w, 1) == 141.6

    # These should be the scan points with the present setup
    assert sorted(wilson_sim.int_ranges_scan.keys()) == sorted([(0,0), (0,1), (1,0),
                                                                (1,1), (2,0), (2,1)])

    # There should be one ocmpi key for this (and all other) scan points...
    assert len(wilson_sim.int_ranges_scan[(0, 0)].keys()) == 1
    # ...and that should be order 3, compounding pattern (1, 1, 2), magn. and pol. indices 0,
    # and interaction ordering (-1,), (2,), (3,)
    assert list(wilson_sim.int_ranges_scan[(0, 0)].keys())[0] == (3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))

    test_range = wilson_sim.int_ranges_scan[(0, 0)][(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))]

    # Pulse 1 (negative wavevector) has base carrier freq = 1650 cm^-1 and is scanned in 100 cm^-1
    # increments over the first scan
    # The base lower range point should be at ~-1792 cm^-1 snapping to -1795 cm^-1 with a res= 5 cm^-1 grid
    # The base upper range point should be at ~-1508 cm^-1 snapping to -1505 cm^-1 with a res= 5 cm^-1 grid
    assert test_range[0] == [-1795., -1505.]

    # Pulse 2 (positive wv) should have the same extent around 2400 cm^-1
    assert test_range[1] == [2255., 2545.]

    # Pulse 3 (pos. wv and cf = 15000 cm^-1) has time deviation 120 fs which is 4/5 of those of pulses 1 and 2
    # The freq. deviation reach should therefore be 5/4 * p1_reach_w = 177 cm^-1
    assert test_range[2] == [14820., 15180.]

    # New scan point, increased cf of w1 by 100 cm^-1
    test_range = wilson_sim.int_ranges_scan[(1, 0)][(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))]

    # Moved 100 cm^-1
    assert test_range[0] == [-1695., -1405.]
    # Unchanged from prev. scan point
    assert test_range[1] == [2255., 2545.]
    assert test_range[2] == [14820., 15180.]

    # Collective range
    test_range_coll = wilson_sim.int_ranges_coll[(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))]

    # Union over all scan points should involve min/max of ranges over scan

    # 3 scan points
    assert test_range_coll[0] == [-1795., -1305.]
    # 2 scan points
    assert test_range_coll[1] == [2255., 2645.]
    # Not scanned, same for every point
    assert test_range_coll[2] == [14820., 15180.]

    # Pulse bank spot checks

    # Pulses found to be overlapping in time should be all relevant singleton pulses themselves plus
    # the (-1, 2) combination

    # Note: (-1, 2) and then (3) is not here ruled in as a valid interaction sequence even though
    # (-1) then (2) then (3) is, since (-1 ,2) is centered earlier than (2) and the thresholds used
    # is fine for (-1), (2), (3), but not (-1, 2), (3)
    assert sorted(list(wilson_sim.pulse_banks_scan[(0,0)].keys())) == sorted([(-1,), (2,), (3,), (-1, 2)])
    # Time maxima were not scanned here so all scan points should have the same result
    assert sorted(list(wilson_sim.pulse_banks_scan[(2, 1)].keys())) == sorted([(-1,), (2,), (3,), (-1, 2)])

    # Pulse carrier freqs should change during relevant scans
    assert wilson_sim.pulse_banks_scan[(0,0)][(-1,)].cf == -1650.
    assert wilson_sim.pulse_banks_scan[(0, 0)][(2,)].cf == 2400.
    assert wilson_sim.pulse_banks_scan[(2, 0)][(-1,)].cf == -1450.
    assert wilson_sim.pulse_banks_scan[(1, 1)][(2,)].cf == 2500.

    # Test that response results match a separate calculation
    t_axis = [simple_term_axis_translation(t, {(1,): ['A'], (1, 2): ['A', 'B']}) for t in
              sim_core.terms_by_order_comp_magn[3, (1, 1, 2), 0].terms]

    axis_pts = {'A': np.linspace(test_range_coll[0][0], test_range_coll[0][1],
                                 int((test_range_coll[0][1] - test_range_coll[0][0]) / w_res) + 1),
                'B': np.linspace(test_range_coll[1][0], test_range_coll[1][1],
                                 int((test_range_coll[1][1] - test_range_coll[1][0]) / w_res) + 1)}

    rsp_result_cmp = spectrum_on_grid(evaluate_response_terms(t_axis,
                                                              molsys_data=molsys_data,
                                                              states_choice=st_choice,
                                                              laser_pol=sim_core.coll_pol_bank[0],
                                                              lineshape_param=ls_param),
                                      axis_points=axis_pts,
                                      box_rule=partial(amplitude_half_widths, dynrange= d_range)
    )

    assert np.allclose(wilson_sim.rsp_results[(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))].amplitude, rsp_result_cmp.amplitude)

    # Test that max elements match
    assert np.amax(np.abs(rsp_result_cmp.amplitude)) == wilson_sim.rsp_maxes[(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))]

    # Test convergence w.r.t resolution: This is more of a "this should be typical behavior" test
    wilson_sim_integrate = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic',
                                            do_integration=True, dynrange=1000,
                                            integration_style='auto', n_dev_w_int=4.0,
                                            lineshape_param=5.0, w_resolution=100., quiet=True)

    ii_ref = np.array([wilson_sim_integrate.int_results.integrated_intensities_time[i] for i in wilson_sim_integrate.int_results.integrated_intensities_time.keys()])

    resolutions = [30., 20., 10.]

    diff = []

    for w_res in resolutions:

        wilson_sim_integrate = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic',
                                                do_integration=True, dynrange=1000,
                                                integration_style='auto', n_dev_w_int=4.0,
                                                lineshape_param=5.0, w_resolution=w_res, quiet=True)

        ii_results = np.array([wilson_sim_integrate.int_results.integrated_intensities_time[i] for i in wilson_sim_integrate.int_results.integrated_intensities_time.keys()])

        diff.append((np.sum(np.square(ii_results - ii_ref)))**0.5)


        ii_ref = copy.deepcopy(ii_results)

    for r in range(1, len(diff)):
        assert diff[r] < diff[r - 1]


def test_find_rsp_skip_ranges():

    # Pseudo EvalRspResult class to build test case
    @dataclass
    class _RspResult:
        amplitude: np.ndarray

    # Testing skip ranges for 2D case

    rsp_results = {}
    test_rsp = np.array([    [0.0,        0.01,  0.08 + 0.08j, 0.0],
                                    [0.0,        2.00,          0.6, 0.2j],
                                    [0.0, 0.16 + 0.1j,         0.1j, 0.25]],
                        dtype=complex)

    # Just an EVV example key
    example_key = (3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,)))

    rsp_results[example_key] = _RspResult(test_rsp)

    maxval = np.amax(np.abs(rsp_results[example_key].amplitude))

    # The first row and column should both be found skippable
    skip_ranges = find_rsp_skip_ranges(rsp_results, maxval/10.)
    assert skip_ranges[example_key][0] == {0}
    assert skip_ranges[example_key][1] == {0}

    # Here, also the third row and fourth column should be found skippable
    skip_ranges = find_rsp_skip_ranges(rsp_results, maxval / 5.)
    assert skip_ranges[example_key][0] == {0, 2}
    assert skip_ranges[example_key][1] == {0, 3}

    # Here, additionally the third column should be found skippable
    skip_ranges = find_rsp_skip_ranges(rsp_results, maxval / 3.)
    assert skip_ranges[example_key][0] == {0, 2}
    assert skip_ranges[example_key][1] == {0, 2, 3}
