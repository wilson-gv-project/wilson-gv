from dataclasses import dataclass
from functools import partial
from .simulation_core import SimulationCore
from ..wilson_system.system_data import MolSystemData
from ..wilson_integrate.integrator import SpectralIntegration
from ..wilson_utils.common_labels import cap_alpha_labels
from ..wilson_derive.term_var_translate import simple_term_axis_translation
from ..wilson_response_evaluate.pipeline import evaluate_response_terms, spectrum_on_grid
from ..wilson_response_evaluate.features import amplitude_half_widths
from math import floor, ceil
import numpy as np
import copy
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from mayavi import mlab

@dataclass
class WilsonSimulation:
    """
    Class to organize and carry out a spectral calculation.

    core: A SimulationCore instance holding information about the experiment and the terms derived to simulate it

    system_data: A MolSystemData instance holding the molecular information needed to evaluate the terms derived to
    simulate the experiment

    states_choice: String: Regime for vibrational states in resonance conditions and perturbed wavefn difference terms:
    Should be either "harmonic" or "anharmonic"

    dynrange: Float or integer: Dynamic range for response amplitude evaluation

    do_integration: Boolean: Do integration over pulse strengths (True) or not (calculating only response function(s))?

    w_resolution: Integer: A choice describing the resolution (units: cm^-1) to be used for a time/freq series
    (including for response functions). The range would follow from the detector's detector_interval attribute, or if
    that is not specified (or integrated detection) there would need to be an auto choice made (and registered) here.
    The grid is by convention taken to have an origin at zero.

    integration_style: String: A choice describing which style of integration will be used. Keeping in mind that other
    development may generalize this, the current span of options that the integrator might recognize are
    "sum_freq" (default), which integrates over sum-frequency components w1, w1 + w2, ..., and "direct", which
    integrates over (non-sum) frequency components w1, w2, ... directly. With the "sum_freq" style, the final w_sigma
    integration with e^i w_sigma t can be omitted to directly yield a w_sigma data series, useful for spectrometer
    detection. It is likely that to begin with, "sum-freq" will be the only available choice for the integrator. I let
    the default choice be "auto", which leaves it to the integrator to make the choice.

    n_dev_w_int: Float or integer: Positive/negative cutoff (around maximum) for frequency window of (compound) pulses:
    Integration ranges will be limited by the windows dictated by this parameter.

    Creates these derived attributes:

    int_ranges_coll: Dictionary: Keys are "ocmpi" tuples of (order, compounding pattern, magnitude condition,
    macroscopic polarization and interaction sequence), values are frequency ranges for each variable
    that cover all integrations over all scan points

    int_ranges_scan: Nested dictionary over scan points and ocmpi indices: As int_ranges_coll but individualized
    over ocmpi cases

    pulse_banks_scan: Dictionary over scan points: Bank of pulses for each scan point

    rsp_results: Indexed by ocmpi: Response functions evaluated at relevant (pulse support) ranges with
    integration_resolution granularity

    TODO: Could be yielded as EvalRspResult attribute?
    rsp_maxes: max(abs) for each rsp result

    rsp_skip_ranges: {ocmpi: {rank: set(skip elements)}} dictionary of elements of each rank of each response function
    deemed small enough to skip during integration

    int_results: SpectralIntegration instance: Results from pulse integration
    """

    core: SimulationCore
    system_data: MolSystemData

    states_choice: str
    dynrange: float | int

    w_resolution: int | float = 2.0

    lineshape_param: int | float = 10.0

    do_integration: bool = False
    do_parallel_integration: bool = False

    integration_style: str = 'auto'
    n_dev_w_int: float | int = 5.0
    # This dynamic range is w.r.t. amplitudes and can roughly be considered as sqrt(resulting dynrange w.r.t. intensities)
    integration_skip_rsp_dynrange = 100

    def __post_init__(self):

        if not self.states_choice in ['harmonic', 'anharmonic']:
            raise ValueError('states_choice must be either harmonic or anharmonic')

        # Get integration ranges for each integration task tuple (indexed by order, compounding pattern,
        # magnitude condition, macroscopic polarization and interaction sequence)
        # int_ranges_coll are collective (union) over all scan points and are for response function evaluation
        # int_ranges_scan are individual to each scan point and are for integration
        self.int_ranges_coll, self.int_ranges_scan, self.pulse_banks_scan = self.__get_integration_ranges_and_pulse_banks()

        # Call evaluator and get/organize return class instances
        self.rsp_results, self.rsp_maxes = self.__get_response_function_elements()

        # TODO: The "skip ranges" data is mainly relevant for integration but is not very demanding to calculate:
        #  Consider putting this inside the do_integration clause
        # Evaluate response result and characterize/categorize zero intervals
        self.rsp_skip_ranges = self.__find_rsp_skip_ranges()

        if self.do_integration:

            # Integrator run; get main return data and diagnostics
            self.int_results = self.__get_integrated_results()

        else:

            self.int_results = None

    def __get_integration_ranges_and_pulse_banks(self):
        """
        Integrator "dry-run": Get integration ranges for each integration task and collective integration ranges

        # TODO: Consider possibly reorganizing these results but decent as is

        returns: int_ranges_coll, int_ranges_scan, pulse_banks_scan
        """

        from wilson_suite.wilson_utils.unit_convertor import per_cm_x_fs

        int_ranges_coll = {}
        int_ranges_scan = {}
        pulse_banks_scan = {}

        # Analyze for each scan element
        for scan_elem in np.ndindex(self.core.experiment.field_analyses.shape):
            # NOTE: There should be optimization opportunities here if needed: Currently, this code
            # constructs integration ranges scan point by scan point which will usually be quite suboptimal;
            # however, analyzing the actual scans offers a chance to recognize invariance or recognize some
            # ranges more directly. Consider also that the integration (and possibly rsp fn evaluation for larger systems)
            # itself is likiely to be the costlier anyway.

            int_ranges_scan[scan_elem] = {}
            pulse_banks_scan[scan_elem] = self.core.experiment.field_analyses[scan_elem].all_valid_pulses

            int_sequences = self.core.experiment.field_analyses[scan_elem].int_sequences_by_order_comp_magn_pol

            # Order, compounding patters, magnitude condition, (macroscopic) polarization tuple
            for ocmp in int_sequences:

                # Translate "m" of ocmp to common "M" index
                found_in_bank = False
                m_common = 0
                curr_magn = self.core.experiment.field_analyses[scan_elem].magnitude_condition_bank[ocmp[2]]

                for i in self.core.coll_magn_bank:
                    if self.core.coll_magn_bank[i] == curr_magn:
                        found_in_bank = True
                        break
                    m_common += 1

                if not found_in_bank:
                    raise ValueError('Magnitude conditions not found in collective bank')

                # Translate "p" of ocmp to common "P" index
                found_in_bank = False
                p_common = 0
                curr_pol = self.core.experiment.field_analyses[scan_elem].pol_avg_vector_bank[ocmp[3]]

                for i in self.core.coll_pol_bank:
                    if self.core.coll_pol_bank[i] == curr_pol:
                        found_in_bank = True
                        break
                    p_common += 1

                if not found_in_bank:
                    raise ValueError('Polarization setup not found in collective bank')

                # Construct current ranges

                # Interaction sequences at this "ocmp tuple"
                for int_seq in int_sequences[ocmp]:

                    # ocMPi is an index which also includes the interaction sequence
                    ocmpi = (ocmp[0], ocmp[1], m_common, p_common, int_seq)

                    # The ranges will also be specific to interaction sequences and will here be kept separately
                    # NOTE: I think they will in general need to be handled separately during the integration,
                    # and any situation where they can usefully be combined (if there actually are any) can be
                    # considered later as optimization

                    # Make the freq ranges for each (compound) pulse in this sequence
                    # Taking carrier freq. -/+ n_dev * freq. domain deviation, then snap to next lower resp. larger
                    # grid point
                    curr_pulse = pulse_banks_scan[scan_elem]

                    curr_freq_ranges_raw = [[curr_pulse[p].cf - self.n_dev_w_int * (per_cm_x_fs / curr_pulse[p].dev),
                                         curr_pulse[p].cf + self.n_dev_w_int * (per_cm_x_fs / curr_pulse[p].dev)]
                                        for p in int_seq]

                    curr_freq_ranges = []

                    # Snap snap
                    for p in curr_freq_ranges_raw:

                        curr_freq_ranges.append(
                            [self.w_resolution * floor(p[0] / self.w_resolution),
                             self.w_resolution * ceil(p[1]/ self.w_resolution)]
                        )

                    # Register the individual (scan-point specific) ranges
                    int_ranges_scan[scan_elem][ocmpi] = copy.deepcopy(curr_freq_ranges)

                    # Register or update the collective ranges

                    # Check if an entry exists for this ocMPi; if not then initalize it with the current ranges
                    if not (ocmpi) in int_ranges_coll:

                        int_ranges_coll[ocmpi] = curr_freq_ranges

                    # Otherwise make union of current and existing ranges
                    # Note: If the current and existing ranges are disjoint, the intervening interval will be included
                    # as well. This is done on the assumption that most scans will altogether create a simply connected
                    # domain. If it doesn't, this will most likely only result in some unnecessary evaluation
                    else:

                        for p in range(len(int_seq)):
                            int_ranges_coll[ocmpi][p] = [
                                min(int_ranges_coll[ocmpi][p][0], curr_freq_ranges[p][0]),
                                max(int_ranges_coll[ocmpi][p][1], curr_freq_ranges[p][1])
                            ]

        return int_ranges_coll, int_ranges_scan, pulse_banks_scan


    def __get_response_function_elements(self):
        """
        Evaluate all response function elements that will be used in the integration

        Returns:

        rsp_results: Response results indexed by ocmpi element

        rsp_maxes: {ocmpi: max(abs(rsp_results[ocmpi]))} (max abs amplitudes for each ocmpi rsp function)
        """

        rsp_results = {}

        rsp_maxes = {}

        # For each ocmpi index:
        for ocmpi in self.int_ranges_coll:

            terms_axis_vars = []

            axis_translation = {}
            axis_points = {}

            acc = 0

            ax_comb_ref = []

            # Determine axis translation, window boxes, points per axis
            # TODO: window_box_dict and points_per_axis: Change to new evaluator arg structure
            for ax in range(len(ocmpi[1]) - 1):

                ax_comb_ref.append(cap_alpha_labels[ax])

                axis_translation[ tuple([i + 1 for i in range(acc + ocmpi[1][ax])] )] = copy.deepcopy(ax_comb_ref)

                points_this_axis = int(round((self.int_ranges_coll[ocmpi][ax][1] - self.int_ranges_coll[ocmpi][ax][0])
                                             / self.w_resolution)) + 1

                # Window boxes snap to overall grid by the range construction
                axis_points[cap_alpha_labels[ax]] = np.linspace(self.int_ranges_coll[ocmpi][ax][0], self.int_ranges_coll[ocmpi][ax][1], points_this_axis)

                acc += ocmpi[1][ax]

            # Translate terms to axis form
            for t in self.core.terms_by_order_comp_magn[(ocmpi[0], ocmpi[1], ocmpi[2])].terms:
                terms_axis_vars.append(simple_term_axis_translation(t, axis_translation))

            # Evaluate the response function's terms
            term_eval_result = evaluate_response_terms(terms_axis_vars,
                                                        molsys_data=self.system_data,
                                                        states_choice=self.states_choice,
                                                        laser_pol=self.core.coll_pol_bank[ocmpi[3]],
                                                        lineshape_param=self.lineshape_param
                                                       )

            # Evaluate on grid
            rsp_result = spectrum_on_grid(term_eval_result,
                                          axis_points = axis_points,
                                          box_rule=partial(
                                              amplitude_half_widths, dynrange=self.dynrange
                                            )
                                          )

            # Register results and max
            rsp_results[ocmpi] = rsp_result
            rsp_maxes[ocmpi] = np.amax(np.abs(rsp_result.amplitude))

        return rsp_results, rsp_maxes

    def __find_rsp_skip_ranges(self):
        """
        By a threshold parameter deriving from integration_skip_rsp_dynrange, determine elements of each
        rank of each response function falling beneath (and thuse considered skippable during integration)

        TODO: Can make "conditional" skip as "skip these for rank 1, but for each passing element for rank 1, skip
         these for rank 2", and so on: Might fit better with the integration recursion's use of this and sparsify
         the integration further

        TODO: (Claude suggestion) Account for differing pulse strengths when comparing different interactions
         (in particular, different-order interactions)

        TODO: Can rename to skip elements? Will wait until first pass at nesting

        Returns: skip_ranges: {ocmpi: {rsp fn rank: set(skippable elements}}
        """

        # Global maximum of response functions and resulting threshold based on dynamic range parameter
        global_max = np.amax(np.array([self.rsp_maxes[i] for i in self.rsp_maxes]))
        global_thres = global_max/self.integration_skip_rsp_dynrange

        skip_ranges = {}

        # NOTE: For now hardcoded 1D, 2D, 3D cases, can extend if ever needed
        for ocmpi in self.rsp_results:

            rsp_abs = np.abs(self.rsp_results[ocmpi].amplitude)

            skip_ranges[ocmpi] = {}

            if len(rsp_abs.shape) == 1:

                skip_ranges[ocmpi][0] = set()

                for i in range(rsp_abs.shape[0]):
                    if rsp_abs[i] > global_thres:
                        continue
                    skip_ranges[ocmpi][0].add(i)

            elif len(rsp_abs.shape) == 2:

                skip_ranges[ocmpi][0] = set()

                for i in range(rsp_abs.shape[0]):

                    skip_candidate = True

                    for j in range(rsp_abs.shape[1]):
                        if rsp_abs[i, j] > global_thres:
                            skip_candidate = False
                            break

                    if skip_candidate:
                        skip_ranges[ocmpi][0].add(i)

                skip_ranges[ocmpi][1] = set()

                for i in range(rsp_abs.shape[1]):

                    skip_candidate = True

                    for j in range(rsp_abs.shape[0]):
                        if rsp_abs[j, i] > global_thres:
                            skip_candidate = False
                            break

                    if skip_candidate:
                        skip_ranges[ocmpi][1].add(i)

            elif len(rsp_abs.shape) == 3:

                skip_ranges[ocmpi][0] = set()

                for i in range(rsp_abs.shape[0]):

                    skip_candidate = True

                    for j in range(rsp_abs.shape[1]):
                        for k in range(rsp_abs.shape[2]):
                            if rsp_abs[i, j, k] > global_thres:
                                skip_candidate = False
                                break

                        if not skip_candidate:
                            break

                    if skip_candidate:
                        skip_ranges[ocmpi][0].add(i)

                skip_ranges[ocmpi][1] = set()

                for i in range(rsp_abs.shape[1]):

                    skip_candidate = True

                    for j in range(rsp_abs.shape[0]):
                        for k in range(rsp_abs.shape[2]):
                            if rsp_abs[j, i, k] > global_thres:
                                skip_candidate = False
                                break

                        if not skip_candidate:
                            break

                    if skip_candidate:
                        skip_ranges[ocmpi][1].add(i)

                skip_ranges[ocmpi][2] = set()

                for i in range(rsp_abs.shape[2]):

                    skip_candidate = True

                    for j in range(rsp_abs.shape[0]):
                        for k in range(rsp_abs.shape[1]):
                            if rsp_abs[j, k, i] > global_thres:
                                skip_candidate = False
                                break

                        if not skip_candidate:
                            break

                    if skip_candidate:
                        skip_ranges[ocmpi][2].add(i)

            else:

                raise ValueError('Response data with > 3 dimensions not supported yet')

        return skip_ranges


    def __get_integrated_results(self):
        """
        Get integration results as SpectralIntegration instance

        returns: int_results: SpectralIntegration instance with the integration results
        """

        int_results = SpectralIntegration(self.core.experiment.detector,
                                          self.int_ranges_coll,
                                          self.int_ranges_scan,
                                          self.pulse_banks_scan,
                                          self.rsp_results,
                                          self.rsp_skip_ranges,
                                          self.w_resolution,
                                          self.integration_style,
                                          do_parallel=self.do_parallel_integration)

        return int_results

    def present_results(self, plot_response = False,
                        plot_freq_intensities = False,
                        plot_time_intensities: bool = False,
                        plot_integrated_time_intensities: bool = False):
        """
        Lightweight method to present some of the key results. For now only plotting real-valued quantities.

        Boolean switches (all default False):

        plot_response: Plot response function intensities?

        plot_freq_intensities: Plot pulse-integrated frequency-domain intensities?

        plot_time_intensities: Plot pulse-integrated time-domain intensities?

        plot_integrated_time_intensities: Plot pulse- and time-integrated time-domain intensities?

        Produces: Various plots according to switches

        TODO: Work out something for plotting amplitudes? Also, abstract 1D, 2D, 3D simple plots to separate routines
        to avoid repetition? Also have something to plot the pulses?
        """

        if plot_response:

            # Plot 1D and 2D response functions
            ocmpi_ctr = 0

            # TODO: Consider how to represent axes w.r.t. wavevectors/phase-matching? Optionally use coeffs for
            #  axis ranges? (Correspondence with plots w.r.t. scan carrier freqs.)

            for ocmpi in self.rsp_results:

                ocmpi_ctr += 1

                curr_rsp = self.rsp_results[ocmpi]

                rsp_dim = len(curr_rsp.amplitude.shape)

                rsp_intensities = np.square(np.absolute(self.rsp_results[ocmpi].amplitude))

                if rsp_dim == 1:

                    plt.plot(curr_rsp.axis_points[cap_alpha_labels[0]], rsp_intensities)
                    plt.savefig('rsp_intensities_' + str(ocmpi_ctr) + '.png', dpi=180)
                    plt.close()

                elif rsp_dim == 2:

                    z_max = np.amax(rsp_intensities)
                    spec_fig = plt.figure(figsize=(6, 6))
                    ax_def = spec_fig.add_subplot(1, 1, 1)
                    # Logarithmic plot

                    palette = ax_def.pcolor(curr_rsp.axis_points[cap_alpha_labels[1]],
                                                  curr_rsp.axis_points[cap_alpha_labels[0]],
                                                  rsp_intensities,
                                                  norm=colors.LogNorm(vmin=z_max / 1000, vmax=z_max),
                                                  cmap='hot_r', shading='nearest')

                    ax_def.set_aspect('equal')
                    colorbar = spec_fig.colorbar(palette, ax=ax_def, extend='max')
                    spec_fig.savefig('rsp_intensities_' + str(ocmpi_ctr) + '.png', dpi=180)

                    plt.close(spec_fig)

                elif rsp_dim == 3:

                    r1, r2, r3 = np.meshgrid(curr_rsp.axis_points[cap_alpha_labels[0]],
                                             curr_rsp.axis_points[cap_alpha_labels[1]],
                                             curr_rsp.axis_points[cap_alpha_labels[2]],)
                    res_field = mlab.pipeline.scalar_field(r1, r2, r3, rsp_intensities)
                    mlab.pipeline.volume(res_field, vmin=min(res_field), vmax=max(res_field))
                    mlab.axes()
                    mlab.savefig('rsp_intensities_' + str(ocmpi_ctr) + '.png', dpi=180)
                    mlab.close()


                else:

                    print('Dimensionality > 3 plotting not supported')

        exp = self.core.experiment

        scan_dimensionality = len(exp.field_analyses.shape)

        scan_dimensions = list(self.core.experiment.field_analyses.shape)

        # TODO for scan dimensions: Decide how to report which attribute was scanned
        #  For now only reporting carrier freq scans with one scan object per scan

        if not all([len(i.scan_objs) == 1 for i in self.core.experiment.scans]):
            return

        for scan in exp.scans:
            if not scan.scan_objs[0].category == 'pulse' and scan.scan_objs[0].subcategory == 'cf':
                return

        scan_ranges = []

        for i in range(scan_dimensionality):

            scan_ranges.append(np.array(
            [j * exp.scans[i].scan_objs[0].coeff + exp.field.pulses[exp.scans[i].scan_objs[0].id].cf
             for j in exp.scans[i].range]))


        if plot_freq_intensities:

            if scan_dimensionality + 1 > 3:
                print('Dimensionality > 3 plotting not yet supported')

            else:

                if scan_dimensionality == 0:

                    plt.plot(self.int_results.freq_pts, self.int_results.intensities_freq)
                    plt.savefig('freq_intensities.png', dpi=180)
                    plt.close()

                else:

                    # NOTE: I make a convention here to have the first ranks correspond to scan points (and the last be
                    # detector points)

                    # Initializing results holder
                    res_for_plot = np.zeros(tuple(scan_dimensions) + (len(self.int_results.freq_pts),))

                    # Fill results
                    for scan_elem in np.ndindex(self.core.experiment.field_analyses.shape):
                        for freq_pt in range(len(self.int_results.freq_pts)):
                            res_for_plot[scan_elem + (freq_pt,)] = self.int_results.intensities_freq[scan_elem][freq_pt]

                    if scan_dimensionality == 1:

                        z_max = np.amax(self.int_results.intensities_freq)
                        spec_fig = plt.figure(figsize=(6, 6))
                        ax_def = spec_fig.add_subplot(1, 1, 1)

                        palette = ax_def.pcolor(scan_ranges[0], self.int_results.freq_pts,
                                                res_for_plot,
                                                norm=colors.LogNorm(vmin=z_max / 1000, vmax=z_max),
                                                cmap='hot_r', shading='nearest')

                        ax_def.set_aspect('equal')
                        colorbar = spec_fig.colorbar(palette, ax=ax_def, extend='max')
                        spec_fig.savefig('freq_intensities.png', dpi=180)
                        plt.close(spec_fig)

                    elif scan_dimensionality == 2:

                        s1, s2, w = np.meshgrid(scan_ranges[0], scan_ranges[1], self.int_results.freq_pts)
                        res_field = mlab.pipeline.scalar_field(s1, s2, w, res_for_plot)
                        mlab.pipeline.volume(res_field, vmin = min(res_field), vmax = max(res_field))
                        mlab.axes()
                        mlab.savefig('freq_intensities.png', dpi=180)
                        mlab.close()

        if plot_time_intensities:

            if scan_dimensionality + 1 > 3:
                print('Dimensionality > 3 plotting not yet supported')

            else:

                if scan_dimensionality == 0:

                    plt.plot(self.int_results.t_pts, self.int_results.intensities_time)
                    plt.savefig('time_intensities.png', dpi=180)
                    plt.close()

                else:

                    # NOTE: Again convention here to have the first ranks correspond to scan points (and the last be
                    # detector points)

                    # Initializing results holder
                    res_for_plot = np.zeros(tuple(scan_dimensions + (len(self.int_results.t_pts),)))

                    # Fill results
                    for scan_elem in np.ndindex(self.core.experiment.field_analyses.shape):
                        for t_pt in range(len(self.int_results.t_pts)):
                            res_for_plot[scan_elem + (t_pt,)] = self.int_results.intensities_time[scan_elem][t_pt]

                    if scan_dimensionality == 1:

                        z_max = np.amax(self.int_results.intensities_time)
                        spec_fig = plt.figure(figsize=(6, 6))
                        ax_def = spec_fig.add_subplot(1, 1, 1)

                        palette = ax_def.pcolor(scan_ranges[0], self.int_results.t_pts,
                                                res_for_plot,
                                                norm=colors.LogNorm(vmin=z_max / 1000, vmax=z_max),
                                                cmap='hot_r', shading='nearest')

                        ax_def.set_aspect('equal')
                        colorbar = spec_fig.colorbar(palette, ax=ax_def, extend='max')
                        spec_fig.savefig('time_intensities.png', dpi=180)
                        plt.close(spec_fig)

                    elif scan_dimensionality == 2:

                        s1, s2, t = np.meshgrid(scan_ranges[0], scan_ranges[1], self.int_results.t_pts)
                        res_field = mlab.pipeline.scalar_field(s1, s2, t, res_for_plot)
                        mlab.pipeline.volume(res_field, vmin = min(res_field), vmax = max(res_field))
                        mlab.axes()
                        mlab.savefig('time_intensities.png', dpi=180)
                        mlab.close()

        if plot_integrated_time_intensities:

            if scan_dimensionality > 3:
                print('Dimensionality > 3 plotting not yet supported')

            else:

                if scan_dimensionality == 0:

                    print('Integrated intensity:', self.int_results.integrated_intensities_time)

                else:

                    # Initializing results holder
                    res_for_plot = np.zeros(tuple(scan_dimensions))

                    # Fill results
                    for scan_elem in np.ndindex(self.core.experiment.field_analyses.shape):

                        res_for_plot[scan_elem] = self.int_results.integrated_intensities_time[scan_elem]

                    if scan_dimensionality == 1:

                        plt.plot(scan_ranges[0], res_for_plot)
                        plt.savefig('integrated_time_intensities.png', dpi=180)
                        plt.close()

                    elif scan_dimensionality == 2:

                        z_max = np.amax(self.int_results.integrated_intensities_time)
                        spec_fig = plt.figure(figsize=(6, 6))
                        ax_def = spec_fig.add_subplot(1, 1, 1)

                        palette = ax_def.pcolor(scan_ranges[1], scan_ranges[0],
                                                res_for_plot,
                                                norm=colors.LogNorm(vmin=z_max / 1000, vmax=z_max),
                                                cmap='hot_r', shading='nearest')

                        ax_def.set_aspect('equal')
                        colorbar = spec_fig.colorbar(palette, ax=ax_def, extend='max')
                        spec_fig.savefig('integrated_time_intensities.png', dpi=180)
                        plt.close(spec_fig)

                    elif scan_dimensionality == 3:

                        s1, s2, s3 = np.meshgrid(scan_ranges[0], scan_ranges[1], scan_ranges[2])
                        res_field = mlab.pipeline.scalar_field(s1, s2, s3, res_for_plot)
                        mlab.pipeline.volume(res_field, vmin=min(res_field), vmax=max(res_field))
                        mlab.axes()
                        mlab.savefig('integrated_time_intensities.png', dpi=180)
                        mlab.close()
