from wilson_suite.wilson_main.wilson_simulation import WilsonSimulation
from wilson_suite.wilson_main.simulation_core import SimulationCore
from wilson_suite.wilson_system.system_data import DataOriginInfo, MolSystemData
from wilson_suite.wilson_utils.paths import SUITE_ROOT
from wilson_suite.wilson_utils.unit_convertor import per_cm_x_fs

# A lightweight EVV experiment with two scans, one for each IR carrier frequency
# Just a few scan points for testing
def evv_2scan_one_magn_xtra_lite():

    from wilson_suite.wilson_experiment.experiment_abstractions import (make_gaussian_pulse, ElectricField,
                                                                        SpecDetector,
                                                                        ScanObject, SpecScan, VibExperiment)

    pulse_ir_1 = make_gaussian_pulse(tc=100.0, cf=1650.0, dev=150.0, maxstr=1.0e-5,
                                     wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=1)

    pulse_ir_2 = make_gaussian_pulse(tc=500.0, cf=2400.0, dev=150.0, maxstr=1.0e-5,
                                     wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=2)

    pulse_uvvis_1 = make_gaussian_pulse(tc=1200.0, cf=15000.0, dev=120.0, maxstr=1.0e-5,
                                        wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=3)

    pulses = (pulse_ir_1, pulse_ir_2, pulse_uvvis_1)

    field_evv = ElectricField(pulses)

    detector_evv = SpecDetector(detection_method='int',
                                detection_polarization=(1.0, 0.0, 0.0),
                                detection_limited_to='only_specified',
                                interaction_filter=[[-1, 2, 3]])

    # Push one carrier freq
    scan_obj_a = ScanObject('pulse', 'cf', id=1, coeff=-1.0)
    scan_range_a = [100.0 * i for i in range(3)]
    scan_a = SpecScan(scan_objs=(scan_obj_a,), range=scan_range_a)

    # Push another carrier freq
    scan_obj_b = ScanObject('pulse', 'cf', id=2, coeff=1.0)
    scan_range_b = [100.0 * i for i in range(2)]
    scan_b = SpecScan(scan_objs=(scan_obj_b,), range=scan_range_b)

    return VibExperiment(field=field_evv,
                            detector=detector_evv,
                            scans=(scan_a, scan_b),
                            tol_n_dev_t=2.0,
                            tol_n_dev_w=3.0,
                            thres_waiting_time=300.0)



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

    wilson_sim = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic',
                                  do_integration=False, dynrange=1000, lineshape_param=5.0,
                                  n_dev_w_int=4.0, w_resolution=5.0)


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

    # rsp_results against separate calc.
    # rsp maxes: Simple

    wilson_sim_integrate = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic',
                                  do_integration=True, dynrange=1000,
                                  integration_style='auto', n_dev_w_int=4.0,
                                  lineshape_param=5.0, w_resolution=100.0)

    # With integration:
    print('spec w results', wilson_sim_integrate.int_results.intensities_freq)

    print('spec time results', wilson_sim_integrate.int_results.intensities_time)

    print('int time results', wilson_sim_integrate.int_results.integrated_intensities_time)
    # Here take intensities_freq as given (to be tested in integrator)
    # Test that detected results are integrated time int
    # rsp_skip_ranges: Relatively simple
