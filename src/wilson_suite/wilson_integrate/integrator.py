import copy
from dataclasses import dataclass
from collections.abc import Sequence
from ..wilson_experiment.experiment_abstractions import SpecDetector
from math import floor, ceil, inf
import numpy as np
import time
import scipy.integrate as scint
import matplotlib.pyplot as plt
import matplotlib.colors as colors

class SumFreqIntegrator:
    """
    Class to represent a sum-frequency integrator

    TODO: Will likely be changed into a function since there is not much of a need for class structure here

    """



    def __init__(self):

        pass

    def integrate(self, comp_pattern, sumfreq_points,
                  rsp_points, pulse_ranges_points, rsp_on_grid, rsp_skip_ranges, pulses_on_grid,
                  parallel = False):
        """
        Integrate a grid-represented collection of pulses and response function over frequency arguments to yield
        a grid-represented sum-frequency array of results. Integration takes place according to the "sum-freq" strategy,
        where, taking w_s as a sum-frequency component, the N integrations (per (compound) pulse) proceed
        (outside to in) over w_s - w_N, w_s - (w_N + w_(N-1), ..., w_1).

        "Points" arguments in the below list refer to positions w.r.t. an overall grid with origin at 0 and increments
        according to the integration granularity. The specific frequency-space values of these grid points are not
        needed here and not passed.

        comp_pattern: Compounding pattern for the current integration request.

        sumfreq_points: Start/end grid positions for the sum-frequency array to be returned

        rsp_points: For each rank of the given response function, start/end grid positions with respect to the
        interaction variables w_i.

        pulse_ranges_points: For each interaction index, start/end grid positions

        rsp_on_grid: The response function as an M-dim array over the interaction indices w.r.t. which it depends
        (either N (if the emission is not compounded with the last interaction), or N - 1 (if there is
        such compounding)), evaluated on the rsp_points-specified grid points.

        rsp_skip_ranges: A dictionary {rank: set(elements)} specifying (if any) which response function elements of
        which rank over which integration contributions can be disregarded because previous analysis deemed them
        neglectable.

        pulses_on_grid: (Compound) pulses in order of interaction index evaluated on the pulse_ranges_points-specified
        grid points.

        parallel: Default False: Parallel (True) or sequential (False) evaluation.

        Returns: integration_result: The integrated result evaluated on the sumfreq_points-specified grid.
        """

        def integrate_recurse(r, acc_pts, rsp_pts, curr_rank, max_rank, emission_compounding,
                              rsp_points, pulse_ranges_points, rsp_on_grid, rsp_skip_ranges,
                              pulses_on_grid, curr_prod):
            """
            Integration recursion

            r: "Remainder" grid point index to be consider. A full run through the integration must "consume" all
            of the original r (in original invocation a sumfreq index).

            acc_pts: Accumulated list of pulses-on-grid indices. Empty list in original invocation.

            rsp_pts: Accumulated list of response-function-on-grid indices (may differ from acc_pts since the respone
            function may have been evaluated on a broader grid than the grid of the pulses at this specific scan point).
            Empty list in original invocation.
            TODO: This parameter can likely be done away with by making the proper array cut before recursion.

            curr_rank: Recursion depth counter and the current rank/interaction index being considered.

            max_rank: Maximum rank/interaction index to be considered.

            emission_compounding: Boolean: True if the emission is compounded with the last interaction, False otherwise

            rsp_points, pulse_ranges_points, rsp_on_grid, rsp_skip_ranges, pulses_on_grid: As specified
            in the parent routine.

            curr_prod: "Current product": Partial pulse-on-grid product result determined at earlier levels of
            recursion.

            Returns: res: A scalar which at the conclusion of the recursion corresponds to one element of
            integration_result in the parent routine.

            TODO: If available, might be possible to make use of factorization hints for the response function
            TODO: Here or outside, handle simplification option to not carry out integration over final pulse if
             emission compounding.
            """

            # Grid points corresponding to current pulse
            curr_min = pulse_ranges_points[curr_rank][0]
            curr_max = pulse_ranges_points[curr_rank][1]

            # Recursion end condition
            if curr_rank == max_rank:

                # The "remainder" must fall within the current pulse's support to be counted
                if r >= curr_min and r <= curr_max:

                    last_pt = r - curr_min

                    # If there is emission compounding, then the response function does not depend
                    # on the final interaction's frequency and the previous recursion rank completely identified
                    # the required element: Therefore form the product of it, the final pulse, and the
                    # accumulated pulse element product of the previous ranks
                    if emission_compounding:

                        return rsp_on_grid[tuple(rsp_pts)] * pulses_on_grid[max_rank][last_pt] * curr_prod

                    # Otherwise, the response function also depends on the final interaction's frequency, so
                    # include that and form the product based on this
                    else:

                        rsp_address = copy.deepcopy(rsp_pts)
                        rsp_address.append(last_pt + pulse_ranges_points[curr_rank][0] - rsp_points[curr_rank][0])

                        return rsp_on_grid[tuple(rsp_address)] * pulses_on_grid[max_rank][last_pt] * curr_prod

                # Otherwise return zero
                else:
                    return 0.0

            # Main recursion
            else:

                res = 0.0
                a_ind = 0

                # Grid components of the current interaction's support
                for p in range(curr_min, curr_max):

                    # Determine location in response function corresponding to the current interaction component
                    new_rsp_pt = a_ind + pulse_ranges_points[curr_rank][0] - rsp_points[curr_rank][0]

                    # Only recurse further if the response function is sufficiently large
                    if not new_rsp_pt in rsp_skip_ranges[curr_rank]:

                        # Make new pulse and response index lists
                        new_acc_pts = copy.deepcopy(acc_pts)
                        new_acc_pts.append(a_ind)

                        new_rsp_pts = copy.deepcopy(rsp_pts)
                        new_rsp_pts.append(new_rsp_pt)

                        # Recurse further, taking p away from the "remainder"
                        res += integrate_recurse(r - p, new_acc_pts, new_rsp_pts, curr_rank + 1, max_rank, emission_compounding,
                                                 rsp_points, pulse_ranges_points, rsp_on_grid, rsp_skip_ranges, pulses_on_grid,
                                                 curr_prod * pulses_on_grid[curr_rank][a_ind])

                    a_ind += 1

                return res

        # Initialize results and determine whether there is emission compounding: There is if the last compounding
        # pattern element is compounded (i.e. it is > 1)
        integration_result = np.zeros((sumfreq_points[1] - sumfreq_points[0] + 1,), dtype=complex)
        emission_compounding = comp_pattern[-1] > 1

        # Sequential execution
        if not parallel:

            # Loop over sum frequency elements
            for p in range(sumfreq_points[0], sumfreq_points[1] + 1):

                # Seed lists to accumulate pulse, response array addresses during recursion
                pts_seed = []
                rsp_pt_seed = []

                integration_result[p - sumfreq_points[0]] = integrate_recurse(p, pts_seed, rsp_pt_seed, 0,
                                                                              len(pulse_ranges_points) - 1,
                                                                              emission_compounding,
                                                                              rsp_points,
                                                                              pulse_ranges_points,
                                                                              rsp_on_grid, rsp_skip_ranges,
                                                                              pulses_on_grid, 1.0)

            return integration_result

        # Parallel execution
        else:

            def integrate_part(pts, offset,
                               emission_compounding, rsp_points, pulse_ranges_points,
                               rsp_on_grid, rsp_skip_ranges, pulses_on_grid, mp_queue):
                """
                Batch workpiece routine

                pts: Sum-freq elements to consider in batch (counting with respect to first sum-frequency element)

                offset: First sum-frequency element position

                mp_queue: Multiprocessing queue to gather results

                Other input arguments: As in above description(s)

                Returns None: Results are gathered in mp_queue and are tuples of sum-freq elements (w.r.t. offset)
                with their calculated results
                """


                integration_result = np.zeros(len(pts), dtype=complex)

                for p in range(len(pts)):

                    pts_seed = []
                    rsp_pt_seed = []

                    integration_result[p] = integrate_recurse(pts[p] + offset, pts_seed, rsp_pt_seed, 0,
                                                              len(pulse_ranges_points) - 1,
                                                              emission_compounding,
                                                              rsp_points,
                                                              pulse_ranges_points,
                                                              rsp_on_grid, rsp_skip_ranges,
                                                              pulses_on_grid, 1.0
                                                              )


                mp_queue.put((pts, integration_result))

                return

            import multiprocessing as mp

            # Batching setup
            prev_start = 0
            num_units = sumfreq_points[1] - sumfreq_points[0] + 1
            # Points per job: This is an adjustable parameter
            pts_per_job = 50
            num_cores = mp.cpu_count()

            # Making separate copies of each important array to possibly let each core work more uninterferedly
            em_comp_core = []
            rsp_p_core = []
            pulse_r_core = []
            rsp_g_core = []
            rsp_sr_core = []
            pulse_g_core = []

            for c in range(num_cores):
                em_comp_core.append(copy.deepcopy(emission_compounding))
                rsp_p_core.append(copy.deepcopy(rsp_points))
                pulse_r_core.append(copy.deepcopy(pulse_ranges_points))
                rsp_g_core.append(copy.deepcopy(rsp_on_grid))
                rsp_sr_core.append(copy.deepcopy(rsp_skip_ranges))
                pulse_g_core.append(copy.deepcopy(pulses_on_grid))

            # Making batches and setting up calls to batch integration routine
            while prev_start < num_units:

                mp_queue = mp.Queue()

                # Set up processes
                processes = [mp.Process(
                    target = integrate_part, args =
                    (list(range(
                        prev_start + c * pts_per_job,
                        min(prev_start + (c + 1) * pts_per_job, num_units))),
                         sumfreq_points[0], em_comp_core[c], rsp_p_core[c], pulse_r_core[c],
                         rsp_g_core[c], rsp_sr_core[c], pulse_g_core[c], mp_queue)
                ) for c in range(num_cores)]

                # Start, gather and close parallel processing
                for proc in processes:
                    proc.start()

                for proc in processes:
                    proc.join()

                for proc in processes:
                    proc.close()

                # Harvest results
                results = [mp_queue.get() for proc in processes]

                # Put results in appropriate position of return array
                for r in results:
                    for elem in range(len(r[0])):

                        integration_result[r[0][elem]] = r[1][elem]

                # Increment starting point for next set of batches
                prev_start += pts_per_job * num_cores

            return integration_result


class DirectIntegrator:
    """
    Class to represent a "direct" integrator

    TODO: Will likely be changed into a function since there is not much of a need for class structure here
    TODO: Write integration routine
    """

    def __init__(self):

        pass

    def integrate(self):

        # Here parallelize as needed (easy to parallelize over time points)

        integration_result = []

        return integration_result

def pad_for_ft(w_data, grid_range):
    """
    Pad results obtained at a specific set of grid points with zeros to make an FFT-amenable grid: The typical
    sum-frequency results will be evaluated with respect to some interval [A, B] on the assumed grid, but for FT,
    the data must be on the form [-A, A] (abs(A) > abs(B)) or [-B, B] (converse).

    w_data: The data to be padded.
    grid_range: [min, max] grid points over which w_data is given.

    Returns: padded_array: The padded array.
    """

    max_abs_sample_point = max(abs(grid_range[0]), abs(grid_range[1]))

    padded_array = np.zeros(2 * max_abs_sample_point + 1, dtype=complex)
    padded_array[grid_range[0] + max_abs_sample_point:grid_range[1] + max_abs_sample_point + 1] = w_data

    return padded_array


@dataclass
class SpectralIntegration:
    """
    Class to organize and carry out (nested) integrations.

    Takes:

    detector: SpecDetector: The experiment's detector.

    int_ranges_coll: Dictionary over ocmpi indices: Collective integration ranges (union over scan points).

    int_ranges_scan: Nested dictionary over scan points and ocmpi indices: Integration ranges for each entry.

    pulse_banks_scan: Dictionary over scan points: Pulse banks for each scan point.

    rsp_results: Dictionary {ocmpi index: EvalRspResult}: Response function results for each ocmpi index.

    # Note: May change during optimization
    rsp_skip_ranges: Dictionary {ocmpi index: {rank: set(skip_points)}}: Overview of elements of each rank of
    response function considered skippable during integration.

    resolution: int or float: Granularity parameter in cm^-1: Distance between grid points during integration.

    style: String: Integration style, one of 'sumfreq': The integration strategy will be ssum-frequency integration,
    'direct': Strategy will be direct integration, 'auto': Strategy will be decided here

    suppl_t_grid: Sequence | None: Not yet meaningfully used: Intended as supplementary grid of requested time-domain
    points for use with "direct" integration.

    """

    detector: SpecDetector

    int_ranges_coll: dict
    # FIXME: Review these declarations: There is likely a better way to organize this (for instance, the pulse banks
    #  and their integration ranges conceptually belong together)

    int_ranges_scan: Sequence
    pulse_banks_scan: Sequence
    rsp_results: dict
    rsp_skip_ranges: dict
    resolution: int | float
    style: str

    # FIXME: Provisional design choice: If data is to be yielded in the time domain
    # with "direct" integration, an additional grid of time points should be provided
    # This is an incomplete solution because a) the detector may specify a desired range
    # (but currently not a resolution) for this, b) a reasonable range (but not necessarily
    # a resolution) may be determined by inspecting the experiment time scale
    # TODO: Work out a consistent regime for handling this in a good way
    suppl_t_grid: Sequence | None = None

    def __post_init__(self):

        # Check if there is actually any integration to do
        if len(self.int_ranges_coll.keys()) == 0:
            raise ValueError('No collective integration ranges')

        # Check if style is valid
        valid_styles = ['sum_freq', 'direct', 'auto']

        if not self.style in valid_styles:
            raise ValueError('Invalid integration style')

        # Determine integration strategy
        self.int_strategy = self.__get_int_strategy()

        # Get integration results
        self.int_results = self.__integrate_all_tasks()


    def __get_int_strategy(self):
        """
        Integration strategy selection logic
        # FIXME: This logic likely will need revision/updates by development

        Returns: int_strategy: String describing the integration strategy: 'sum_freq' or 'direct'
        """

        if self.style == 'sum_freq':
            int_strategy = 'sum_freq'

        elif self.style == 'direct':

            if self.suppl_t_grid is None:
                raise ValueError('A supplementary time-domain grid is needed for direct integration')

            else:
                int_strategy = 'direct'

        # The 'auto' integration choice for now chooses 'sum_freq' if freq. detection or time/integrated time
        # detection with no supplementary time-domain grid, or 'direct' if time/integrated time
        # detection with a supplementary time-domain grid given
        elif self.style == 'auto':

            if self.detector.detection_method == 'freq':
                int_strategy = 'sum_freq'

            elif self.detector.detection_method in ['time', 'int']:

                # FIXME: Choosing 'sum_freq' in this situation may perform slower than necessary
                # because the time-domain bins are fixed by the frequency-domain bins (and may be different from
                # than what is sufficient in the specific situation). Not sure whether to warn about this - will first
                # see if it's actually a problem in practice first
                if self.suppl_t_grid is None:
                    int_strategy = 'sum_freq'
                else:
                    int_strategy = 'direct'

        else:
            raise ValueError('Invalid integration style')

        return int_strategy

    def __integrate_all_tasks(self):
        """
        Carry out all integration tasks and produce the result

        TODO: Reconsider the design: It may be just as well to produce all the results (freq, time, integrated time)
         and store them as separate attributes. This is because the FFT and intensity integrations are likely not
         costly compared to the pulse integrations themselves.

        TODO: Decide
         a) Which or both of amplitude and intensity data will be yielded,
         b) any further detailed data that should also be yielded/kept (ocmpi?)

        Returns: Integration results: Composition currently varies with detection method
        """

        if not self.int_strategy == 'sum_freq':
            raise NotImplementedError('Only sum-frequency integration currently implemented')

        if self.int_strategy == 'sum_freq':

            integrator = SumFreqIntegrator()

            # Go through collective pulse ranges and determine the achievable sum-frequency
            # range over the experiment

            # Any collective pulse range will bound this range
            achievable_sumfreq_range = [inf, -inf]

            for ocmpi in self.int_ranges_coll:

                curr_sumfreq = [sum([i[0] for i in self.int_ranges_coll[ocmpi]]),
                                sum([i[1] for i in self.int_ranges_coll[ocmpi]])
                                ]

                if curr_sumfreq[0] < achievable_sumfreq_range[0]:
                    achievable_sumfreq_range[0] = curr_sumfreq[0]

                if curr_sumfreq[1] > achievable_sumfreq_range[1]:
                    achievable_sumfreq_range[1] = curr_sumfreq[1]

            # If the detector is 'freq' and has a specified range, use it (snapping to overall grid points)
            if self.detector.detection_method == 'freq' and self.detector.detection_interval is not None:

                    s_det_int = sorted(self.detector.detection_interval)

                    detector_range = [self.resolution * floor(s_det_int[0]  / self.resolution),
                                      self.resolution * ceil(s_det_int[1]  / self.resolution)]

                    # Also walk through achievable ranges and raise error if no sum-freq component is inside the range
                    # FIXME: Disjoint "ocmpi" intervals are not handled completely here: A detector can sit in the middle
                    #  of an "ocmpi dark spot".
                    if detector_range[0] > achievable_sumfreq_range[1] or detector_range[1] < achievable_sumfreq_range[0]:
                        raise ValueError("No experiment signal is within the detector's frequency range")

                    # FIXME: Consider registering this as attribute and splitting off above functionality into own routine
                    #  However, may need to rethink how to align this with "direct" integration, which would not use this.
                    sumfreq_range = detector_range

            # Otherwise, have the detection range be the achievable range
            else:
                    sumfreq_range = achievable_sumfreq_range

            # Sumfreq starts/ends at grid points
            sumfreq_points = [round(sumfreq_range[0]/self.resolution), round(sumfreq_range[1]/self.resolution)]

            # Main integration calls, initialize result holders
            int_results = {}
            int_results_sum = {}

            # FIXME: To be rmvd once this ad hoc plotting moved to WilsonSimulation plotting functionality
            pltd_rsp = False

            # For each scan point:
            for scan_elem in self.int_ranges_scan:

                # Progress printing, keep until more consistent handling later
                ctime = time.time()
                print('Scan element:', scan_elem)

                # Individual scan element result holders
                int_results_sum[scan_elem] = np.zeros((sumfreq_points[1] - sumfreq_points[0] + 1,), dtype=complex)
                int_results[scan_elem] = {}

                # For each ocmpi index at this scan point
                for ocmpi in self.int_ranges_scan[scan_elem]:

                    # Express all ranges (sumfreq, rsp fn, (compound) pulses) as increments of grid and
                    # calculate pulses on a range that snaps to the grid
                    curr_int_ranges_snap = [[self.resolution * floor(p[0]  / self.resolution),
                                             self.resolution * ceil(p[1]  / self.resolution)]
                                             for p in self.int_ranges_scan[scan_elem][ocmpi]]

                    # Pulse ranges start/end at grid points, pulses evaluated on grid range
                    pulse_ranges_points = []
                    pulses_on_grid = []

                    for p in range(len(curr_int_ranges_snap)):
                        pulse_ranges_points.append([round(curr_int_ranges_snap[p][0] / self.resolution),
                                                    round(curr_int_ranges_snap[p][1] / self.resolution) ] )

                        pulses_on_grid.append(
                                self.pulse_banks_scan[scan_elem][ocmpi[4][p]].evalFreqSpace(
                                    np.linspace(curr_int_ranges_snap[p][0], curr_int_ranges_snap[p][1],
                                        pulse_ranges_points[p][1] - pulse_ranges_points[p][0] + 1)
                                )
                            )

                    rsp_points = []

                    for ax in self.rsp_results[ocmpi].axis_points:
                        rsp_points.append([round(self.rsp_results[ocmpi].axis_points[ax][0] / self.resolution),
                                           round(self.rsp_results[ocmpi].axis_points[ax][-1] / self.resolution)])


                    # Integrate and yield as array
                    # FIXME: Currently hardcoded parallel/sequential switch, make into config parameter with default
                    int_results[scan_elem][ocmpi] = integrator.integrate(
                        ocmpi[1],
                        sumfreq_points,
                        rsp_points,
                        pulse_ranges_points,
                        self.rsp_results[ocmpi].amplitude,
                        self.rsp_skip_ranges[ocmpi],
                        pulses_on_grid,
                        parallel=True
                    )

                    # FIXME: Migrate
                    if not pltd_rsp:

                        rsp_intn = np.square(np.absolute(self.rsp_results[ocmpi].amplitude))

                        z_max = np.amax(rsp_intn)
                        spec_fig = plt.figure(figsize=(6, 6))
                        ax_def = spec_fig.add_subplot(1, 1, 1)
                        # Logarithmic plot


                        palette = ax_def.pcolor(np.arange(rsp_points[1][0]*self.resolution, (rsp_points[1][1] + 1)*self.resolution, self.resolution),
                                                -1.0*np.arange(rsp_points[0][0] * self.resolution, (rsp_points[0][1] + 1) * self.resolution, self.resolution),
                                                rsp_intn,
                                                norm=colors.LogNorm(vmin=z_max / 1000, vmax=z_max),
                                                cmap='hot_r', shading='nearest')
                        ax_def.set_aspect('equal')
                        colorbar = spec_fig.colorbar(palette, ax=ax_def, extend='max')
                        spec_fig.savefig('rsp_plot.png', dpi=180)
                        plt.close(spec_fig)

                        pltd_rsp = True

                    # FIXME: Migrate
                    #plt.plot(np.arange(pulse_ranges_points[0][0] * self.resolution, (pulse_ranges_points[0][1] + 1) * self.resolution,
                    #                   self.resolution),
                    #         pulses_on_grid[0])
                    #plt.savefig('p1_' + str(scan_elem) + '.png')
                    #plt.close()
                    #plt.plot(np.arange(pulse_ranges_points[1][0] * self.resolution, (pulse_ranges_points[1][1] + 1) * self.resolution,
                    #                   self.resolution),
                    #         pulses_on_grid[1])
                    #plt.savefig('p2_' + str(scan_elem) + '.png')
                    #plt.close()

                    #plt.plot(np.arange(pulse_ranges_points[2][0] * self.resolution, (pulse_ranges_points[2][1] + 1) * self.resolution,
                    #                   self.resolution),
                    #         pulses_on_grid[2])
                    #plt.savefig('p3_' + str(scan_elem) + '.png')
                    #plt.close()


                print('Processed in:', time.time() - ctime)



                for ocmpi in int_results[scan_elem]:
                    int_results_sum[scan_elem] += int_results[scan_elem][ocmpi]


            if self.detector.detection_method == 'freq':

                intensity_results_freq = {}

                for scan_elem in int_results_sum:
                    intensity_results_freq[scan_elem] = np.square(np.absolute(int_results_sum[scan_elem]))

                return intensity_results_freq

            # FIXME: Migrate
            #for scan_elem in int_results_sum:
            # intensity_results_freq = {}
            #    intensity_results_freq[scan_elem] = np.square(np.absolute(int_results_sum[scan_elem]))
            #
            #    plt.plot(np.arange(sumfreq_points[0]*self.resolution, (sumfreq_points[1] + 1)*self.resolution, self.resolution ),
            #        intensity_results_freq[scan_elem])
            #    plt.savefig('plt_' + str(scan_elem) + '.png')
            #    plt.close()


            if self.detector.detection_method in ['time', 'int']:

                int_results_t = {}
                intensity_results_time = {}

                for scan_elem in int_results_sum:

                    # Fourier transform to time domain after padding
                    int_results_t[scan_elem] = np.array(np.fft.fft(np.fft.fftshift(pad_for_ft(int_results_sum[scan_elem], sumfreq_points))))

                for scan_elem in int_results_sum:
                    intensity_results_time[scan_elem] = np.square(np.absolute(int_results_t[scan_elem]))

                    # FIXME: Migrate
                    #    plt.plot(range(len(intensity_results_time[scan_elem])), intensity_results_time[scan_elem])
                    #    plt.savefig('plt_t' + str(scan_elem) + '.png')
                    #    plt.close()

                # Return the time-domain intensities
                if self.detector.detection_method == 'time':

                    return intensity_results_time

                # Return the time-integrated intensities
                elif self.detector.detection_method == 'int':

                    int_results_time_integrated = {}

                    for scan_elem in int_results_t:

                        # TODO: Determine and use appropriate dt for correct proportionality
                        int_results_time_integrated[scan_elem] = scint.trapezoid(intensity_results_time[scan_elem])

                    return int_results_time_integrated
