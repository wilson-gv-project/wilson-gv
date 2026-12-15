import numpy as np
from dataclasses import dataclass
from wilson_suite.wilson_integrate.integrator import sumfreq_integrate, pad_for_ft, SpectralIntegration
from wilson_suite.wilson_experiment.canned_experiments.evv_2scan import evv_2scan_one_magn_xtra_lite
from wilson_suite.wilson_utils.unit_convertor import per_cm_x_fs
from math import isclose

# For the real-valued test case in test_sumfreq_integrate, assert the integral values
# Allow a skip offset for comparing equivalent cases generated over a smaller window
def int_assert_helper(cand, skip_begin, skip_end):

    # (Explanations wrt. skip_begin = 0, skip_end = 0)

    # The pulses can min give element 156 and max give element 182, so the first 6 and last 2 elements
    # of the result must be zero by this

    # Pulse 1 starts at element 2 (counting from 0)
    # Pulse 2 starts at element 4
    # Pulse 3 starts at element 3

    # So a further 9 elements after the first 6 must be zero = first 15 must be zero
    # Same argument for end: Last 9 must be zero

    for i in range(15 - skip_begin):
        assert cand[i].real == 0.
        assert cand[i].imag == 0.
    for i in range(26 - skip_begin, 35 - skip_begin - skip_end):
        assert cand[i].real == 0.
        assert cand[i].imag == 0.

    # All in between must be nonzero with these rsp, pulse values

    # First nonzero contrib: Only one contrib: First nonzero elem of each pulse (all wt 1), rsp wt 2 -> result 2
    assert isclose(cand[15 - skip_begin].real, 2., rel_tol=1e-10)
    assert isclose(cand[15 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 (non-zero) elem 2 (w 2) and rest same as res[15] = 4
    # b) p3 elem 1 (w 1),
    #   b1) p2 elem 1 (w 1), p1 elem 2 (w 2), rsp w 1 = 2
    #   b2) p2 elem 2 (w 1), p1 elem 1 (w 1), rsp w 2 = 2
    # Total 8
    assert isclose(cand[16 - skip_begin].real, 8., rel_tol=1e-10)
    assert isclose(cand[16 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 3 (w 3), rest same as res[15] = 6
    # b) p3 elem 2 (w 2), rest same as res[16] b) = 8
    # c) p3 elem 1 (w 1),
    #   c1) p2 1 (w 1), p1 3 (w 2), rsp w 1 = 2
    #   c2) p2 2 (w 1), p1 2 (w 2), rsp w 1 = 2
    #   c3) p2 3 (w 1), p1 1 (w 1), rsp w 2 = 2
    # Total 20
    assert isclose(cand[17 - skip_begin].real, 20., rel_tol=1e-10)
    assert isclose(cand[17 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 4 (w 2), rest same as res[15] = 4
    # b) p3 elem 3 (w 3), rest same as res[16] b) = 12
    # c) p3 elem 2 (w 2), rest same as res[17] c) = 12
    # d) p3 elem 1 (w 1),
    #   d1) p2 1 (w 1), p1 4 (w 1), rsp w 1 = 1
    #   d2) p2 2 (w 1), p1 3 (w 2), rsp w 1 = 2
    #   d3) p2 3 (w 1), p1 2 (w 1), rsp w 1 = 2
    #   d4) p2 4 (w 1), p1 1 (w 1), rsp w 2 = 2
    # Total 35
    assert isclose(cand[18 - skip_begin].real, 35., rel_tol=1e-10)
    assert isclose(cand[18 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[15] = 2
    # b) p3 elem 4 (w 2), rest same as res[16] b) = 8
    # c) p3 elem 3 (w 3), rest same as res[17] c) = 18
    # d) p3 elem 2 (w 2), rest same as res[18] d) = 14
    # e) p3 elem 1 (w 1),
    #   e1) p2 2 (w 1), p1 4 (w 1), rsp w 1 = 1
    #   e2) p2 3 (w 1), p1 3 (w 2), rsp w 1 = 2
    #   e3) p2 4 (w 1), p1 2 (w 2), rsp w 1 = 2
    # Total 47
    assert isclose(cand[19 - skip_begin].real, 47., rel_tol=1e-10)
    assert isclose(cand[19 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[16] b) = 4
    # b) p3 elem 4 (w 2), rest same as res[17] c) = 12
    # c) p3 elem 3 (w 3), rest same as res[18] d) = 21
    # d) p3 elem 2 (w 2), rest same as res[19] e) = 10
    # NB name: f) p3 elem 1 (w 1),
    #   f1) p2 3 (w 1), p1 4 (w 1), rsp w 1 = 1
    #   f2) p2 4 (w 1), p1 3 (w 2), rsp w 1 = 2
    # Total 50
    assert isclose(cand[20 - skip_begin].real, 50., rel_tol=1e-10)
    assert isclose(cand[20 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[17] c) = 6
    # b) p3 elem 4 (w 2), rest same as res[18] d) = 14
    # c) p3 elem 3 (w 3), rest same as res[19] e) = 15
    # d) p3 elem 2 (w 2), rest same as res[20] f) = 6
    # NB name: g) p3 elem 1 (w 1),
    #   g1) p2 4 (w 1), p1 4 (w 1), rsp w 1 = 1
    # Total 42
    assert isclose(cand[21 - skip_begin].real, 42., rel_tol=1e-10)
    assert isclose(cand[21 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[18] d) = 7
    # b) p3 elem 4 (w 2), rest same as res[19] e) = 10
    # c) p3 elem 3 (w 3), rest same as res[20] f) = 9
    # d) p3 elem 2 (w 2), rest same as res[21] g) = 2
    # Total 28
    assert isclose(cand[22 - skip_begin].real, 28., rel_tol=1e-10)
    assert isclose(cand[22 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[19] e) = 5
    # b) p3 elem 4 (w 2), rest same as res[20] f) = 6
    # c) p3 elem 3 (w 3), rest same as res[21] g) = 3
    # Total 14
    assert isclose(cand[23 - skip_begin].real, 14., rel_tol=1e-10)
    assert isclose(cand[23 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[20] f) = 3
    # b) p3 elem 4 (w 2), rest same as res[21] g) = 2
    # Total 5
    assert isclose(cand[24 - skip_begin].real, 5., rel_tol=1e-10)
    assert isclose(cand[24 - skip_begin].imag, 0., rel_tol=1e-10)

    # Next (last nonzero):
    # a) p3 elem 5 (w 1), rest same as res[21] g) = 1
    assert isclose(cand[25 - skip_begin].real, 1., rel_tol=1e-10)
    assert isclose(cand[25 - skip_begin].imag, 0., rel_tol=1e-10)

def test_sumfreq_integrate():

    # Testing with EVV_style compounding pattern
    comp_pattern = (1, 1, 2)

    # Using simple rsp and pulses on grid

    # Box pulse 2, pyramid pulses 1 (even) and 3 (odd)
    mock_pulse_1 = np.zeros((8,))
    mock_pulse_2 = np.zeros((10,))
    mock_pulse_3 = np.zeros((11,))

    mock_pulse_1[2:6] = np.array([1., 2., 2., 1.])
    mock_pulse_2[4:8] = np.ones((4,))
    mock_pulse_3[3:8] = np.array([1., 2., 3., 2., 1.])

    mock_pulses = [mock_pulse_1, mock_pulse_2, mock_pulse_3]

    # Box rsp with one larger row
    mock_rsp = np.zeros((11, 9))
    mock_rsp[1:6, 2:12] = np.ones((5, 7))
    mock_rsp[2, 2:] += np.ones((7,))

    # The (overall) sum-freq points here envelop the current achievable sum-freq points and the rsp fn
    # spans a wider range than the current pulses
    sf_pts = [150, 184]
    rsp_pts = [[-16, -6], [23, 31]]
    pr_pts = [[-16, -9,], [22, 31], [150, 160]]

    # Here a "no skip" setup
    rsp_skip = {0: set(), 1: set()}

    res = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skip, mock_pulses, parallel=False)

    # Assert values are as expected
    int_assert_helper(res, 0, 0)

    # Skipping a zero row/col of rsp, result should be unchanged since only zero rows were rmvd from consideration
    rsp_skipzero = {0: {0, 6, 8,}, 1: {1,}}
    res_skipzero = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skipzero, mock_pulses)

    assert res_skipzero.shape == res.shape

    for i in range(len(res)):
        assert res[i] == res_skipzero[i]

    # Skipping also nonzero rsp data, assert changed result
    rsp_skipnonzero = {0: {0, 3, 6, 8, }, 1: {1, 5}}
    res_skipnonzero = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skipnonzero, mock_pulses)

    assert res_skipnonzero.shape == res.shape

    found_diff = False
    for i in range(len(res)):
        if not res[i] == res_skipnonzero[i]:
            found_diff = True

    assert found_diff

    # Parallel execution
    res_parallel = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skip, mock_pulses, parallel=True)

    # Assert parallel result == sequential result
    for i in range(len(res)):
        assert res[i] == res_parallel[i]

    # Complex-valued results (with simpler integration setup)

    comp_pattern = (1, 2)

    # Box pulse 2, pyramid pulses 1 (even) and 3 (odd)
    mock_pulse_1 = np.zeros((5,), dtype=complex)
    mock_pulse_2 = np.zeros((7,), dtype=complex)

    mock_pulse_1[0:3] = np.array([1. + 1.j, 2. + 1.j, 2. - 1.j], dtype=complex)
    mock_pulse_2[1:3] = np.array([1. + 1.j, 2.], dtype=complex)

    mock_pulses = [mock_pulse_1, mock_pulse_2]

    mock_rsp = np.zeros((8,), dtype=complex)
    mock_rsp[0:3] = np.array([1., 2. - 2.j, 3.j], dtype=complex)

    sf_pts = [152, 162]
    rsp_pts = [[2, 9]]
    pr_pts = [[2, 6], [150, 156]]

    rsp_skip = {0: set()}

    res = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skip, mock_pulses, parallel=False)

    # The first result element must be zero because it requires both pulses at element 1, but pulse 2 is zero there
    # The last six elements must likewise be zero

    for i in range(1):
        assert res[i] == 0.
    for i in range(5, 11):
        assert res[i] == 0.

    # First nonzero contrib: p2 elem 1 = 1 + 1j, p1 elem 1 = 1 + 1j, rsp elem 1 = 1: 2j
    assert res[1] == 2.j

    # Next:
    # a) p2 elem 2 = 2,      p1 elem 1 = 1 + 1j, rsp elem 1 = 1     : 2 + 2j
    # b) p2 elem 1 = 1 + 1j, p1 elem 2 = 2 + 1j, rsp elem 2 = 2 - 2j: (1 + 3j) * (2 - 2j) = 8 + 4j
    # Total: 10 + 6j
    assert res[2] == 10. + 6.j

    # Next:
    # a) p2 elem 2 = 2,      p1 elem 2 = 2 + 1j, rsp elem 2 = 2 - 2j:  (4 + 2j) * (2 - 2j) = 12 - 4j
    # b) p2 elem 1 = 1 + 1j, p1 elem 3 = 2 - 1j, rsp elem 3 = 3j    : -3 + 9j
    # Total: 9 + 5j
    assert res[3] == 9. + 5.j

    # Next:
    # a) p2 elem 2 = 2, p1 elem 3 = 2 - 1j, rsp elem 3 = 3j         : 6 + 12j
    assert res[4] == 6. + 12.j

def test_pad_for_ft():

    # Mock data to be used in padding
    w_data = np.ones((5,))

    # Should here give a 13 point range with w_data at the end
    grid_range_a = [2, 6]
    padded = pad_for_ft(w_data, grid_range_a)
    expected = np.array([0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1.])

    assert len(padded) == len(expected)
    for i in range(len(expected)):
        assert padded[i] == expected[i]

    # Should here give a 9 point range with w_data at the end
    grid_range_b = [0, 4]
    padded = pad_for_ft(w_data, grid_range_b)
    expected = np.array([0., 0., 0., 0., 1., 1., 1., 1., 1.])

    assert len(padded) == len(expected)
    for i in range(len(expected)):
        assert padded[i] == expected[i]

    # Should here give a 5 point range with only w_data (no padding added)
    grid_range_c = [-2, 2]
    padded = pad_for_ft(w_data, grid_range_c)
    expected = np.array([1., 1., 1., 1., 1.])

    assert len(padded) == len(expected)
    for i in range(len(expected)):
        assert padded[i] == expected[i]

    # Should here give a 7 point range with w_data at the beginning
    grid_range_d = [-3, 1]
    padded = pad_for_ft(w_data, grid_range_d)
    expected = np.array([1., 1., 1., 1., 1., 0., 0.,])

    assert len(padded) == len(expected)
    for i in range(len(expected)):
        assert padded[i] == expected[i]

# Pseudo EvalRspResult class to build test case
@dataclass
class _EvalRspResult:

    axis_points: dict[str, np.ndarray]
    amplitude: np.ndarray


# Pseudo EmPulse class to build test case
@dataclass
class _EmPulse:

    first_nonzero: int
    env: np.ndarray

    # Take w (dummy vals) and return envelope of same shape with self.env inserted at first_nonzero
    def evalFreqSpace(self, w):

        res = np.zeros(len(w))
        res[self.first_nonzero:self.first_nonzero + len(self.env)] = self.env

        return res


def test_spectral_integration():

    detector = evv_2scan_one_magn_xtra_lite().detector

    # Setting up for a resolution 50 cm^-1 scan: The chosen parameters should reproduce
    # the (real-valued) test_sumfreq_integrate test case
    resolution = 50.0

    # Pulse -1: Integration reach (-800, -450)
    # Pulse 2: Integration reach (1100, 1550)
    # Pulse 3: Integration reach (7500, 8000)
    p1 = _EmPulse(2, np.array([1., 2., 2., 1.]))
    p2 = _EmPulse(4, np.ones((4,)))
    p3 = _EmPulse(3, np.array([1., 2., 3., 2., 1.]))
    pulse_range_core = [[-800, -450], [1100, 1550], [7500, 8000]]

    int_r_scan = {(0,0): {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_core}}

    # Collective range here same as "scan" range since there is only one scan point
    int_r_coll = {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_core}

    # SF reach should by this scan point alone be 7800, 9100

    # Pulse bank
    pulse_b_scan = {(0, 0): {(2,): p2, (-1,): p1, (3,): p3}}

    # Response function
    mock_rsp_arr = np.zeros((11, 9))
    mock_rsp_arr[1:6, 2:12] = np.ones((5, 7))
    mock_rsp_arr[2, 2:] += np.ones((7,))
    rsp_axes = {'A': np.linspace(-800., -300, 11), 'B': np.linspace(1150., 1550, 9)}
    rsp_results = {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): _EvalRspResult(rsp_axes, mock_rsp_arr)}

    # Non-skipping
    rsp_skip = {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): {0: set(), 1: set()}}

    # Carry out integration (sequential)
    int_res = SpectralIntegration(detector, int_r_coll, int_r_scan, pulse_b_scan, rsp_results, rsp_skip, resolution,
                                  'auto', do_parallel=False, quiet=True)

    # The sum-freq points should start at the lowest achievable sum-freq and end at the highest, in resolution increments
    test_sumfreq_range = np.arange(sum([i[0] for i in pulse_range_core]), sum([i[1] for i in pulse_range_core]) + resolution, resolution)

    assert len(test_sumfreq_range) == len(int_res.freq_pts)

    for i in range(len(test_sumfreq_range)):
        assert test_sumfreq_range[i] == int_res.freq_pts[i]

    # There should be two integrations being carried out in this case, so scaling back the results by
    # dw_measure**2 should yield the same results as the (non-scaled) results of test_sumfreq_integrate, only
    # over a shorter head/tail (starting 6 pts later and ending 2 pts earlier)
    dw_measure_sq = resolution**2 / (2.0 * np.pi)

    # The present sum-freq range [7800, 9100] correspond to point ranges [156, 182] with this resolution
    # The template ad-hoc comparison case assumes [150, 184],
    # Offsets for ad-hoc comparison routines are therefore 6 and -4 ("take away 6 and give back 4 to get net -2")
    int_assert_helper(int_res.amplitudes_freq[(0,0)]/dw_measure_sq, 6, 2)

    # Testing t_pts
    # The sum-freq point range runs to 182, so there should be 365 padded points for an increment of
    # 2 * pi * per_cm_x_fs / (2 * 9100 + 50)
    dt = 2 * np.pi * per_cm_x_fs / 18250
    assert np.allclose(int_res.t_pts, np.arange(0, 365) * dt)

    # Testing that frequency intensities are absolute square of frequency amplitudes
    # NOTE (Claude finding): Intensities are multiplied by per_cm_x_fs factor to correspond in magnitude to
    # time-domain intensities (as obtained by FT)
    assert np.allclose(int_res.intensities_freq[(0, 0)], per_cm_x_fs * np.square(np.absolute(int_res.amplitudes_freq[(0, 0)])))

    # Testing that time amplitudes are FT of padded freq amplitudes

    # Manual padding
    test_pad_freq_ampl = np.zeros(365, dtype=complex)
    test_pad_freq_ampl[338:] = int_res.amplitudes_freq[(0,0)]

    # Further measure factor from integration
    test_ampl_time = dw_measure_sq**0.5 * np.array(np.fft.fft(np.fft.ifftshift(test_pad_freq_ampl)))

    assert np.allclose(int_res.amplitudes_time[(0, 0)], test_ampl_time)

    # Testing that time intensities are absolute square of time amplitudes
    assert np.allclose(int_res.intensities_time[(0, 0)], np.square(np.absolute(int_res.amplitudes_time[(0, 0)])))

    # Testing that "integrated time intensities" are the dt-weighted sum of the time intensities
    test_integr_time = np.sum(int_res.intensities_time[(0, 0)]) * dt
    assert isclose(test_integr_time, int_res.integrated_intensities_time[(0,0)], rel_tol=1e-10)

    # Testing that the resolution-weighted sum of frequency domain intensities are the
    # same as the "integrated time intensities"
    test_integr_freq = np.sum(int_res.intensities_freq[(0, 0)]) * resolution
    assert abs( (test_integr_time - test_integr_freq)/ test_integr_freq) <= 0.00001

    # Make more scan points



    # Altered pulse -1

    # Shifted but starting point not shifted: Should give different results to first case
    p1_b = _EmPulse(2, np.array([1., 2., 2., 1.]))
    pulse_range_b = [[-750, -400], [1100, 1550], [7500, 8000]]

    # Shifted and starting point shifted equivalently: Should give same result as first case
    p1_c = _EmPulse(0, np.array([1., 2., 2., 1.]))
    pulse_range_c = [[-700, -350], [1100, 1550], [7500, 8000]]

    # Shifted and starting point shifted but not equivalently: Should give different results to first case
    p1_d = _EmPulse(3, np.array([1., 2., 2., 1.]))
    pulse_range_d = [[-650, -300], [1100, 1550], [7500, 8000]]


    int_r_scan = {
                  (0, 0): {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_core},
                  (1, 0): {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_b},
                  (2, 0): {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_c},
                  (3, 0): {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): pulse_range_d}
                  }

    int_r_coll = {(3, (1, 1, 2), 0, 0, ((-1,), (2,), (3,))): [[-800, -300], [1100, 1550], [7500, 8000]]}

    # Pulse bank
    pulse_b_scan = {
                    (0, 0): {(2,): p2, (-1,): p1, (3,): p3},
                    (1, 0): {(2,): p2, (-1,): p1_b, (3,): p3},
                    (2, 0): {(2,): p2, (-1,): p1_c, (3,): p3},
                    (3, 0): {(2,): p2, (-1,): p1_d, (3,): p3}
    }

    # Carry out integration
    int_res_more_scan = SpectralIntegration(detector, int_r_coll, int_r_scan, pulse_b_scan, rsp_results, rsp_skip, resolution,
                                  'auto', do_parallel=False, quiet=True)

    ii_00 = int_res_more_scan.integrated_intensities_time[(0,0)]
    ii_10 = int_res_more_scan.integrated_intensities_time[(1, 0)]
    ii_20 = int_res_more_scan.integrated_intensities_time[(2, 0)]
    ii_30 = int_res_more_scan.integrated_intensities_time[(3, 0)]

    # Not equivalent situations so should give different results
    assert ii_00 != ii_10
    # Here, the pulse setup is equivalent to the base case
    # Should give same result, but note that total extent of scan points now have increased the sumfreq range
    # ("skipping -1 elements" at end w.r.t. base case "skip 2")
    int_assert_helper(int_res_more_scan.amplitudes_freq[(0, 0)] / dw_measure_sq, 6, -1)
    # Here the pulse is nonzero in same positions as (0, 0) but defined over a different range
    # (i.e. the pulse area of definition has shifted but the nonzero domain has been moved back correspondingly)
    # Should give same result as ii_00
    assert ii_00 == ii_20
    int_assert_helper(int_res_more_scan.amplitudes_freq[(2, 0)] / dw_measure_sq, 6, -1)
    # Not equivalent situations
    assert ii_00 != ii_30
    # Also not equivalent situations
    assert ii_10 != ii_30

