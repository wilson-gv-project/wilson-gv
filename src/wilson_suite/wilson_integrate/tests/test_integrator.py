import numpy as np
from wilson_suite.wilson_integrate.integrator import sumfreq_integrate, pad_for_ft, SpectralIntegration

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
    rsp_pts = [[-16, 6], [23, 31]]
    pr_pts = [[-16, -9,], [22, 31], [150, 160]]

    # Here a "no skip" setup
    rsp_skip = {0: set(), 1: set()}

    res = sumfreq_integrate(comp_pattern, sf_pts, rsp_pts, pr_pts, mock_rsp, rsp_skip, mock_pulses, parallel=False)

    # The pulses can min give element 156 and max give element 182, so the first 6 and last 2 elements
    # of the result must be zero by this

    # Pulse 1 starts at element 2 (counting from 0)
    # Pulse 2 starts at element 4
    # Pulse 3 starts at element 3

    # So a further 9 elements after the first 6 must be zero = first 15 must be zero
    # Same argument for end: Last 9 must be zero

    for i in range(15):
        assert res[i] == 0.
    for i in range(26, 35):
        assert res[i] == 0.

    # All in between must be nonzero with these rsp, pulse values

    # First nonzero contrib: Only one contrib: First nonzero elem of each pulse (all wt 1), rsp wt 2 -> result 2
    assert res[15] == 2.

    # Next:
    # a) p3 (non-zero) elem 2 (w 2) and rest same as res[15] = 4
    # b) p3 elem 1 (w 1),
    #   b1) p2 elem 1 (w 1), p1 elem 2 (w 2), rsp w 1 = 2
    #   b2) p2 elem 2 (w 1), p1 elem 1 (w 1), rsp w 2 = 2
    # Total 8
    assert res[16] == 8.

    # Next:
    # a) p3 elem 3 (w 3), rest same as res[15] = 6
    # b) p3 elem 2 (w 2), rest same as res[16] b) = 8
    # c) p3 elem 1 (w 1),
    #   c1) p2 1 (w 1), p1 3 (w 2), rsp w 1 = 2
    #   c2) p2 2 (w 1), p1 2 (w 2), rsp w 1 = 2
    #   c3) p2 3 (w 1), p1 1 (w 1), rsp w 2 = 2
    # Total 20
    assert res[17] == 20.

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
    assert res[18] == 35.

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
    assert res[19] == 47.

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[16] b) = 4
    # b) p3 elem 4 (w 2), rest same as res[17] c) = 12
    # c) p3 elem 3 (w 3), rest same as res[18] d) = 21
    # d) p3 elem 2 (w 2), rest same as res[19] e) = 10
    # NB name: f) p3 elem 1 (w 1),
    #   f1) p2 3 (w 1), p1 4 (w 1), rsp w 1 = 1
    #   f2) p2 4 (w 1), p1 3 (w 2), rsp w 1 = 2
    # Total 50
    assert res[20] == 50.

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[17] c) = 6
    # b) p3 elem 4 (w 2), rest same as res[18] d) = 14
    # c) p3 elem 3 (w 3), rest same as res[19] e) = 15
    # d) p3 elem 2 (w 2), rest same as res[20] f) = 6
    # NB name: g) p3 elem 1 (w 1),
    #   g1) p2 4 (w 1), p1 4 (w 1), rsp w 1 = 1
    # Total 42
    assert res[21] == 42

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[18] d) = 7
    # b) p3 elem 4 (w 2), rest same as res[19] e) = 10
    # c) p3 elem 3 (w 3), rest same as res[20] f) = 9
    # d) p3 elem 2 (w 2), rest same as res[21] g) = 2
    # Total 28
    assert res[22] == 28

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[19] e) = 5
    # b) p3 elem 4 (w 2), rest same as res[20] f) = 6
    # c) p3 elem 3 (w 3), rest same as res[21] g) = 3
    # Total 14
    assert res[23] == 14

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[20] f) = 3
    # b) p3 elem 4 (w 2), rest same as res[21] g) = 2
    # Total 5
    assert res[24] == 5

    # Next:
    # a) p3 elem 5 (w 1), rest same as res[21] g) = 1
    assert res[25] == 1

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

def test_spectral_integration():

    # Test that freq intensities make time intensities and integr. intensities under resp. fft, num. integration
    # By previous tests I can take assume the integrator itself and FT padding is working
    # I can therefore take out rsp values, pulses and their points and call the integrator directly
    # The results (amplitudes_freq) should match what I get from SpectralIntegration
    # Can then independently make the other integration-derived results
    # Also test other incidental attributes (integration strategy, freq pts, t pts)

    pass

