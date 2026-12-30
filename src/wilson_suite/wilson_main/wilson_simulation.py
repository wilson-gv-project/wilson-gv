from dataclasses import dataclass
from functools import partial
from .simulation_core import SimulationCore
from ..wilson_system.system_data import MolSystemData
from ..wilson_integrate.integrator import SpectralIntegration
from ..wilson_utils.common_labels import cap_alpha_labels
from ..wilson_derive.term_var_translate import simple_term_axis_translation
from ..wilson_response_evaluate.pipeline import evaluate_response_terms, spectrum_on_grid
from ..wilson_response_evaluate.features import amplitude_half_widths
from math import floor, ceil, inf
import numpy as np
import copy

def find_rsp_skip_ranges(rsp_results: dict, thres: float | int) -> dict[tuple, dict[int, set]]:
    """
    By a threshold parameter deriving from integration_skip_rsp_dynrange, determine elements of each
    rank of each response function falling beneath (and thuse considered skippable during integration)

    thres: float or int: Threshold value under which elements are considered skippable

    TODO: Can make "conditional" skip as "skip these for rank 1, but for each passing element for rank 1, skip
     these for rank 2", and so on: Might fit better with the integration recursion's use of this and sparsify
     the integration further

    TODO: (Claude suggestion) Account for differing pulse strengths when comparing different interactions
     (in particular, different-order interactions)

    TODO: Can rename to skip elements? Will wait until first pass at nesting

    Returns: skip_ranges: {ocmpi: {rsp fn rank: set(skippable elements}}
    """

    skip_ranges = {}

    # NOTE: For now hardcoded 1D, 2D, 3D cases, can extend if ever needed
    for ocmpi in rsp_results:

        # Comparing with abs vals
        rsp_abs = np.abs(rsp_results[ocmpi].amplitude)

        skip_ranges[ocmpi] = {}

        # Rank 1 response fn
        if len(rsp_abs.shape) == 1:

            skip_ranges[ocmpi][0] = set()

            # Skip unless value is > threshold
            for i in range(rsp_abs.shape[0]):
                if rsp_abs[i] > thres:
                    continue
                skip_ranges[ocmpi][0].add(i)

        # Rank 2
        elif len(rsp_abs.shape) == 2:

            # Rows
            skip_ranges[ocmpi][0] = set()

            for i in range(rsp_abs.shape[0]):

                skip_candidate = True

                # Skip unless any element of row is > thres
                for j in range(rsp_abs.shape[1]):
                    if rsp_abs[i, j] > thres:
                        skip_candidate = False
                        break

                if skip_candidate:
                    skip_ranges[ocmpi][0].add(i)

            skip_ranges[ocmpi][1] = set()

            # Column
            for i in range(rsp_abs.shape[1]):

                skip_candidate = True

                # Skip unless any element of column is > thres
                for j in range(rsp_abs.shape[0]):
                    if rsp_abs[j, i] > thres:
                        skip_candidate = False
                        break

                if skip_candidate:
                    skip_ranges[ocmpi][1].add(i)

        # Rank 3
        elif len(rsp_abs.shape) == 3:

            skip_ranges[ocmpi][0] = set()

            # "Rank 1 line"
            for i in range(rsp_abs.shape[0]):

                skip_candidate = True

                # Skip unless any element of plane is > thres
                for j in range(rsp_abs.shape[1]):
                    for k in range(rsp_abs.shape[2]):
                        if rsp_abs[i, j, k] > thres:
                            skip_candidate = False
                            break

                    if not skip_candidate:
                        break

                if skip_candidate:
                    skip_ranges[ocmpi][0].add(i)

            skip_ranges[ocmpi][1] = set()

            # "Rank 2 line"
            for i in range(rsp_abs.shape[1]):

                skip_candidate = True

                # Skip unless any element of plane is > thres
                for j in range(rsp_abs.shape[0]):
                    for k in range(rsp_abs.shape[2]):
                        if rsp_abs[j, i, k] > thres:
                            skip_candidate = False
                            break

                    if not skip_candidate:
                        break

                if skip_candidate:
                    skip_ranges[ocmpi][1].add(i)

            skip_ranges[ocmpi][2] = set()

            # "Rank 3 line"
            for i in range(rsp_abs.shape[2]):

                skip_candidate = True

                # Skip unless any element of plane is > thres
                for j in range(rsp_abs.shape[0]):
                    for k in range(rsp_abs.shape[1]):
                        if rsp_abs[j, k, i] > thres:
                            skip_candidate = False
                            break

                    if not skip_candidate:
                        break

                if skip_candidate:
                    skip_ranges[ocmpi][2].add(i)

        else:

            raise ValueError('Response data with > 3 dimensions not supported yet')

    return skip_ranges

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

    do_parallel_integration: Boolean: If do_integration, integrate by parallel (True) or sequential (False) computation?

    w_resolution: Integer: A choice describing the resolution (units: cm^-1) to be used for a time/freq series
    (including for response functions). The range would follow from the detector's detector_interval attribute, or if
    that is not specified (or integrated detection) there would need to be an auto choice made (and registered) here.
    The grid is by convention taken to have an origin at zero.

    lineshape_param: Float: Lineshape parameter (units: cm^-1) for Lorentzian line shapes during response
    function evaluation. Default: 10.0 (somewhat broad lineshapes).

    exclude_modes: Tuple of integers: Mode indices describing modes to exclude from response function evaluation.
    Default: () (do not exclude any modes).

    integration_style: String: A choice describing which style of integration will be used. Keeping in mind that other
    development may generalize this, the current span of options that the integrator might recognize are
    "sum_freq" (default), which integrates over sum-frequency components w1, w1 + w2, ..., and "direct", which
    integrates over (non-sum) frequency components w1, w2, ... directly. With the "sum_freq" style, the final w_sigma
    integration with e^i w_sigma t can be omitted to directly yield a w_sigma data series, useful for spectrometer
    detection. It is likely that to begin with, "sum-freq" will be the only available choice for the integrator. I let
    the default choice be "auto", which leaves it to the integrator to make the choice.

    n_dev_w_int: Float or integer: Positive/negative cutoff (around maximum) for frequency window of (compound) pulses:
    Integration ranges will be limited by the windows dictated by this parameter.

    integration_skip_rsp_dynrange: float or integer: Dynamic range under which rsp elements/rows are considered
    skippable for integration purposes

    quiet: Boolean: Permit (False) or don't permit (True) progress printing

    Creates these derived attributes:

    int_ranges_coll, int_ranges_scan, pulse_banks_scan: See __get_integration_ranges_and_pulse_banks return description

    rsp_results, rsp_maxes: See __get_response_function_elements return description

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

    exclude_modes: tuple[int, ...] = ()



    do_integration: bool = False
    do_parallel_integration: bool = False

    integration_style: str = 'auto'
    n_dev_w_int: float | int = 5.0
    # This dynamic range is w.r.t. amplitudes and can roughly be considered as sqrt(resulting dynrange w.r.t. intensities)
    integration_skip_rsp_dynrange: float | int = inf

    quiet: bool = False

    def __post_init__(self):

        if not self.states_choice in ['harmonic', 'anharmonic']:
            raise ValueError('states_choice must be either harmonic or anharmonic')

        # Get integration ranges for each integration task tuple (indexed by order, compounding pattern,
        # magnitude condition, macroscopic polarization and interaction sequence)
        # int_ranges_coll are collective (union) over all scan points and are for response function evaluation
        # int_ranges_scan are individual to each scan point and are for integration
        self.int_ranges_coll, self.int_ranges_scan, self.pulse_banks_scan = self.__get_integration_ranges_and_pulse_banks()

        # Call evaluator and get/organize return class instances
        self.term_eval_results, self.rsp_results, self.rsp_maxes = self.__get_response_function_elements()

        # TODO: The "skip ranges" data is mainly relevant for integration but is not very demanding to calculate:
        #  Could be put inside do_integration clause if appropriate, but no harm in keeping here for now
        # Characterize/categorize integration-skippable parts of response results
        self.rsp_skip_ranges = find_rsp_skip_ranges(self.rsp_results,
                                                    np.amax(
                                                        np.array([self.rsp_maxes[i] for i in self.rsp_maxes])) /
                                                        self.integration_skip_rsp_dynrange
                                                    )

        if self.do_integration:

            # Integrator run; get main return data and diagnostics
            self.int_results = self.__get_integrated_results()

        else:

            self.int_results = None

    def __get_integration_ranges_and_pulse_banks(self):
        """
        Integrator "dry-run": Get integration ranges for each integration task and collective integration ranges

        # TODO: Consider possibly reorganizing these results but decent as is

        Returns:

        int_ranges_coll: Dictionary: Keys are "ocmpi" tuples of (order, compounding pattern, magnitude condition,
        macroscopic polarization and interaction sequence), values are frequency ranges for each variable
        that cover all integrations over all scan points

        int_ranges_scan: Nested dictionary over scan points and ocmpi indices: As int_ranges_coll but individualized
        over ocmpi cases

        pulse_banks_scan: Dictionary over scan points: Bank of pulses for each scan point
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

        rsp_results: {ocmpi: EvalRspResult} Response functions for each ocmpi index, evaluated at relevant
        (pulse support) ranges with self.w_resolution granularity

        rsp_maxes: {ocmpi: max(abs(rsp_results[ocmpi]))} (max abs amplitudes for each ocmpi rsp function)
        """

        term_eval_results = {}
        rsp_results = {}

        rsp_maxes = {}

        # For each ocmpi index:
        for ocmpi in self.int_ranges_coll:

            # Skip evaluation if there are no response terms for this ocm index
            if len(self.core.terms_by_order_comp_magn[(ocmpi[0], ocmpi[1], ocmpi[2])].terms) == 0:
                continue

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
                                                        lineshape_param=self.lineshape_param,
                                                        exclude_modes=self.exclude_modes,
                                                       )

            # Evaluate on grid
            rsp_result = spectrum_on_grid(term_eval_result,
                                          axis_points = axis_points,
                                          box_rule=partial(
                                              amplitude_half_widths, dynrange=self.dynrange
                                            )
                                          )

            # Register results and max
            term_eval_results[ocmpi] = term_eval_result
            rsp_results[ocmpi] = rsp_result
            rsp_maxes[ocmpi] = np.amax(np.abs(rsp_result.amplitude))

        return term_eval_results, rsp_results, rsp_maxes


    def __get_integrated_results(self):
        """
        Get integration results as SpectralIntegration instance

        returns: int_results: SpectralIntegration instance with the integration results
        """

        return SpectralIntegration(self.core.experiment.detector,
                                          self.int_ranges_coll,
                                          self.int_ranges_scan,
                                          self.pulse_banks_scan,
                                          self.rsp_results,
                                          self.rsp_skip_ranges,
                                          self.w_resolution,
                                          self.integration_style,
                                          do_parallel = self.do_parallel_integration,
                                          quiet = self.quiet)
