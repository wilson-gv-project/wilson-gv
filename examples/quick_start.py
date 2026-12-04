from wilson_suite.wilson_experiment.experiment_abstractions import (make_gaussian_pulse, ElectricField, SpecDetector,
                                                                    ScanObject, SpecScan, VibExperiment)


from wilson_suite.wilson_main.wilson_simulation import WilsonSimulation
from wilson_suite.wilson_main.simulation_core import SimulationCore
from wilson_suite.wilson_system.system_data import DataOriginInfo, MolSystemData
from wilson_suite.wilson_utils.paths import SUITE_ROOT

# Here working on recreating usage similar to quick_start.ipynb, terms_inspection.ipynb, README.md:
#
# Plan:
# a) Set up an EVV experiment OK
# b) get the response terms and report them, (see further terms emerge with different thresholds (higher time tolerance))
# c) run the simulation without integration (making response plot),
# d) run with integration (making detection plot),
# e) turn into notebook, replacing older notebooks and updating README.md,
# f) upd any generation of test data to use new functionality,
# g) rm older code which by e)/f) will become unused (axes/indep. variables, old wilson-main abstractions

# a)

# Adapted from evv_2scan_one_magn, shown here in detail for instruction

# Setup for an "EVV" experiment with scans of each IR pulse's carrier frequency

# First IR pulse: Maximum at 100 fs, base carrier freq. 1200 cm^-1, time deviation param. 150 fs,
# strength coefficient 1e-5, wavevector is z direction, (linearly) polarized along x direction
pulse_ir_1 = make_gaussian_pulse(tc=100.0, cf=1200.0, dev=150.0, maxstr=1.0e-5,
                                 wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=1)

# Second IR pulse: Maximum at 500 fs, base carrier freq. 2200 cm^-1
pulse_ir_2 = make_gaussian_pulse(tc=500.0, cf=2200.0, dev=150.0, maxstr=1.0e-5,
                                 wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=2)

# UV/VIS pulse: Maximum at 1200 fs, base carrier freq. 17000 cm^-1
pulse_uvvis_1 = make_gaussian_pulse(tc=1200.0, cf=17000.0, dev=150.0, maxstr=1.0e-5,
                                    wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=3)

# Use these pulses to make a (reference) field (w.r.t. which scans will be done)
field_evv = ElectricField((pulse_ir_1, pulse_ir_2, pulse_uvvis_1))

# Set up a detector that detects the time-integrated intensity of light polarized along the x direction,
# is positioned facing the -k1 + k2 + k3 direction (wherever that will be in the experiment in which it is
# used), and filters detection to only light which has interacted with those specific pulses (whatever they
# will be in the experiment)
detector_evv = SpecDetector(detection_method='int',
                            detection_polarization=(1.0, 0.0, 0.0),
                            detection_limited_to='only_specified',
                            interaction_filter=[[-1, 2, 3]])

# Make a scan that scans the carrier frequency of the pulse with ID 1 over the
# interval [0, -400] cm^-1 at 20 cm^-1 intervals (note the negative coefficient)
scan_obj_a = ScanObject('pulse', 'cf', id=1, coeff=-1.0)
scan_a = SpecScan(scan_objs=(scan_obj_a,), range=[20.0 * i for i in range(21)])

# Make another scan that scans the carrier freq. of the ID 2 pulse over [0, 600] cm^-1
# at 20 cm^-1 intervals
scan_obj_b = ScanObject('pulse', 'cf', id=2, coeff=1.0)
scan_b = SpecScan(scan_objs=(scan_obj_b,), range=[20.0 * i for i in range(31)])

# Generate an experiment with the above (reference) field, detector and scans,
# where the field analysis under scan points will consider a pulse to be "on" for 2 (time-domain)
# deviations around its maximum, take 3 (freq-domain) deviations around each (compound) pulse to establish a
# range to rule in/out vibrational resonance possibility, and tolerate up to 300 fs of "off" time between
# (compound) pulses when ruling in/out possible interaction sequences of pulses
experiment_evv = VibExperiment(field=field_evv,
                               detector=detector_evv,
                               scans=(scan_a, scan_b),
                               tol_n_dev_t=2.0,
                               tol_n_dev_w=3.0,
                               thres_waiting_time=300.0)

# TODO: Show various information from the experiment instance: Dimensionality and maybe some from the field analysis
#  (like valid pulse compoundings)

# Specify anharmonicity order limits (total, mechanical, electrical) for derivation of terms
tot_anharm_limit = 1
mech_anharm_limit = 1
el_anharm_limit = 1

# Make a "simulation core" from the generated experiment and anharmonicity limits, containing the
# the derived response function terms and overview of properties needed to evaluate them
sim_core = SimulationCore(experiment=experiment_evv, total_anharm_limit=tot_anharm_limit,
                          mech_anharm_limit=mech_anharm_limit, el_anharm_limit=el_anharm_limit)

# TODO: Show various information such as the response function terms and the collected "properties needed" information

# Now on to the numerical evaluation

# Generate a data origin reference telling that we will here get our data from a Gaussian output file at
# the specified location
data_origin = DataOriginInfo(source_type='gaussian',
                             base_file_loc=f'{SUITE_ROOT}/data_for_tests/g16_formaldehyde_B3LYPcc_pVQZ.out')

# Set up a "molecular system data" object using the specified data origin and requesting the properties
# necessary to evaluate the experiment
molsys_data = MolSystemData.from_output_file(data_origin, sim_core.props.names())

# Carry out a simulation with the generated simulation core and molecular system data, specifying
# that energy levels not resulting from a Hermite integral are to use anharmonically corrected values,
# that we are here not requesting integration (so evaluating only response functions on their grids),
# that we will neglect contributions that are 1000 or more times weaker than each response function's maximum,
# and that we request a frequency-domain resolution of 2.0 cm^-1
wilson_sim = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic', do_integration=False,
                              dynrange=1000, w_resolution=2.0)

# TODO: Plot and show response fn

# Carry out a simulation like above, but where we request integration and use a coarser 10 cm^-1 resolution and
# let the integrator decide the integration strategy ("sumfreq" or "direct"), integrating in a 4 (freq domain) deviation
# window around each (compound) pulse
wilson_sim_integrated = WilsonSimulation(core=sim_core, system_data=molsys_data, states_choice='anharmonic',
                                         do_integration=True, dynrange=1000, w_resolution=10.0, integration_style='auto',
                                         n_dev_w_int=4.0)

# TODO: Plot and show the (coarser) response fn and the integrated (detected) results, also show e.g.
#  freq domain results?