import copy
import numpy as np

"""
Routines for orientational averaging. Follows the procedure described in Andrews, Thirunamachandran: J. Chem. Phys. 67, 5026

General notes:
 
1) These routines are intended to support calculation up to rank 6 orientational averages for linearly polarized
light, where each light vector is polarized along a single laboratory-axis Cartesian direction.

2) At rank 5, a subset of linearly independent isomers was chosen in accordance with the reference's procedure. There is
a miniscule but nonzero uncertainty by me that this somehow disregards something in the general situation.  
"""

def get_pol_tensor(pol_tensor: float | np.ndarray,
                   pol: list[list | tuple] | tuple[list | tuple]) -> float | np.ndarray:
    """
    Create polarization tensor from individual 3D polarization vectors of incident light by forming Kronecker product
    Polarization vector elements are in general complex-valued
    Initial call should have value of pol_tensor be 1.0

    pol_tensor: Float or numpy ndarray (depending on recursion level)

    pol: List of lists: 3D polarization vectors

    Recursive: Topmost return is a rank len(pol) 3 x 3 x 3 ... array (or the original pol_tensor float if no
     polarization considered)
    """

    if len(pol) == 0:
        return pol_tensor


    else:
        return get_pol_tensor(np.kron(pol_tensor, np.array(copy.deepcopy(pol[0]))), pol[1:])


def get_iso_f(n: int):
    """
    Get an f (or also called g when applied to microscopic part) term

    n: Integer: Requested tensor rank

    Returns: List of f elements, each of make_iso_f_element structure: Each outermost list entry corresponds to an
    isomer, each such entry has two entries where the first is for sign +1 entries and the second is for sign -1
    entries; each such entry is a list of tuples corresponding to tensor elements of that category
    """

    if n == 2:

        return [
            _make_iso_f_element(2, [_mdk(0, 1)], []),
        ]


    elif n == 3:

        return [
            _make_iso_f_element(3, [], [_mdl(0, 1, 2)]),
        ]

    elif n == 4:

        return [
            _make_iso_f_element(4, [_mdk(0, 1), _mdk(2, 3)], []),
            _make_iso_f_element(4, [_mdk(0, 2), _mdk(1, 3)], []),
            _make_iso_f_element(4, [_mdk(0, 3), _mdk(1, 2)], [])
        ]

    elif n == 5:

        return [
            _make_iso_f_element(5, [_mdk(3, 4)], [_mdl(0, 1, 2)]),
            _make_iso_f_element(5, [_mdk(2, 4)], [_mdl(0, 1, 3)]),
            _make_iso_f_element(5, [_mdk(2, 3)], [_mdl(0, 1, 4)]),
            _make_iso_f_element(5, [_mdk(1, 4)], [_mdl(0, 2, 3)]),
            _make_iso_f_element(5, [_mdk(1, 3)], [_mdl(0, 2, 4)]),
            _make_iso_f_element(5, [_mdk(1, 2)], [_mdl(0, 3, 4)])
        ]

    elif n == 6:

        return [
            _make_iso_f_element(6, [_mdk(0, 1), _mdk(2, 3), _mdk(4, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 1), _mdk(2, 4), _mdk(3, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 1), _mdk(2, 5), _mdk(3, 4)], []),
            _make_iso_f_element(6, [_mdk(0, 2), _mdk(1, 3), _mdk(4, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 2), _mdk(1, 4), _mdk(3, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 2), _mdk(1, 5), _mdk(3, 4)], []),
            _make_iso_f_element(6, [_mdk(0, 3), _mdk(1, 2), _mdk(4, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 3), _mdk(1, 4), _mdk(2, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 3), _mdk(1, 5), _mdk(2, 4)], []),
            _make_iso_f_element(6, [_mdk(0, 4), _mdk(1, 2), _mdk(3, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 4), _mdk(1, 3), _mdk(2, 5)], []),
            _make_iso_f_element(6, [_mdk(0, 4), _mdk(1, 5), _mdk(2, 3)], []),
            _make_iso_f_element(6, [_mdk(0, 5), _mdk(1, 2), _mdk(3, 4)], []),
            _make_iso_f_element(6, [_mdk(0, 5), _mdk(1, 3), _mdk(2, 4)], []),
            _make_iso_f_element(6, [_mdk(0, 5), _mdk(1, 4), _mdk(2, 3)], [])
        ]

    else:

        raise ValueError('Unsupported get_iso_f order:', n)


def get_pol_laser(pol: list[list | tuple] | tuple[list | tuple]):
    """
    Calculate transposed 'laser polarization term' (the term (A * f) in (A * f * M * g * P) in JCP 141, 204103)

    pol: list (or tuple) of len 3 lists (tuples) specifying polarization vectors

    Returns: A list of coefficients of A * f, whose length is the number of isomers at the relevant rank
    """

    A = 1.0

    A = get_pol_tensor(A, pol)
    A = np.reshape(A, tuple([len(pol[i]) for i in range(len(pol))]))

    f = get_iso_f(len(pol))

    # NOTE: This is real-valued for now since it only currently deals with linear polarization and assumed overall
    # phase of zero. If any of these conditions are relaxed this must be changed to be complex-valued
    pl = np.zeros((len(f)))

    for i in range(len(f)):

        for j in range(len(f[i][0])):
            pl[i] += A[tuple(f[i][0][j])]

        for j in range(len(f[i][1])):
            pl[i] -= A[tuple(f[i][1][j])]

    return [float(i) for i in pl]


def _mdk(a: int, b: int):
    """
    Kronecker delta over three spatial dimensions

    Takes integers a and b for ranks and returns list of dictionaries each of valid pairs of axes for these ranks
    """

    return [
        {a: 0, b: 0},
        {a: 1, b: 1},
        {a: 2, b: 2}
    ]


def _mdl(a: int, b: int, c: int) -> list[list[dict]]:
    """
    Levi-Civita terms

    Takes integers a, b, c for ranks and returns two lists, each consisting of dictionaries each of valid triples of
    axes for these ranks:
    - The first list contains elements to be considered with a factor +1 ("forwards" permutations)
    - The second list contains elements to be considered with a factor -1 ("backwards" permutations)
    """

    return [
        [{a: 0, b: 1, c: 2},
         {a: 1, b: 2, c: 0},
         {a: 2, b: 0, c: 1}],
        [{a: 2, b: 1, c: 0},
         {a: 1, b: 0, c: 2},
         {a: 0, b: 2, c: 1}]
    ]


def _iso_f_element_recurse(kron: list, lc: list, iso_f: list[list]):
    """
    Helper function: Take lists of Kronecker and Levi-Civita (resp. mdk() or mdl(), see
    return structure there) dictionaries of rank : element pairs and return a set of valid collected axis combinations

    kron: List of Kronecker symbol dictionaries
    lc: List of Levi-Civita symbol dictionary lists

    iso_f: Should in initial invoocation be [[['dummy' for i in range(n)]], []], that is, a "blank" isomer with dummies
    on the positive sign side

    Returns a 2-element list of lists: Each such list consists of valid full axis combinations represented as lists
    """

    # If still Kronecker symbols to handle
    if len(kron) > 0:

        # Make new iso_f, nonzero Kronecker always resolves to positive sign so keep in same boxes
        new_iso_f = [[], []]

        # Sign bins
        for s in range(2):

            # Entries in this sign bin
            for i in range(len(iso_f[s])):

                # Kronecker pair dictionaries
                for j in kron[0]:
                    curr_iso_f = copy.deepcopy(iso_f[s][i])

                    # Ranks of Kronecker pair dictionary keys: "Elements of these (key) ranks must have these Cartesian
                    # axis values"
                    for k in j.keys():
                        curr_iso_f[k] = j[k]

                    new_iso_f[s].append(copy.deepcopy(curr_iso_f))

        # Next rank of Kronecker (or move on to L-C, or end of recursion)
        return _iso_f_element_recurse(kron[1:], lc, new_iso_f)

    else:

        # If still Levi-Civita symbols to handle
        if len(lc) > 0:

            # Make new iso_f, will now assign some alternatingly depending on L-C sign
            new_iso_f = [[], []]

            # Sign bins
            for s in range(2):

                # Entries in this sign bin
                for i in range(len(iso_f[s])):

                    # Positive-sign L-C entries
                    for j in lc[0][0]:
                        curr_iso_f = copy.deepcopy(iso_f[s][i])

                        # Ranks of Levi-Civita triplet dictionary keys: "Elements of these (key) ranks must have
                        # these Cartesian axis values"
                        for k in j.keys():
                            curr_iso_f[k] = j[k]

                        new_iso_f[s].append(copy.deepcopy(curr_iso_f))

                    # Negative-sign L-C entries
                    for j in lc[0][1]:
                        curr_iso_f = copy.deepcopy(iso_f[s][i])

                        # Ranks of Levi-Civita triplet dictionary keys: "Elements of these (key) ranks must have
                        # these Cartesian axis values"
                        for k in j.keys():
                            curr_iso_f[k] = j[k]

                        new_iso_f[(s + 1) % 2].append(copy.deepcopy(curr_iso_f))

            # Next rank of L-C (or end of recursion)
            return _iso_f_element_recurse(kron, lc[1:], new_iso_f)

        # End of recursion
        else:

            return iso_f


def _make_iso_f_element(n: int, kron: list, lc:list) -> list[list[tuple]]:
    """
    Determine full set of valid axis values for each rank given a string of Kronecker deltas and Levi-Civita symbols
    for individual doubles/triples of ranks. This is an element of the f (g) vector

    n: Total order (strictly speaking redundant when all ranks are represented in the Kronecker/Levi-Civita collection)
    kron: List of Kronecker delta valid axis values for given ranks (see mdk())
    lc: List of two lists (coefficient +1 and -1): Levi-Civita valid axis values for given ranks (see mdl())

    Returns two lists of lists:
    - The first list contains elements (each element set a tuple) to be considered with a factor +1
    ("forwards" permutations)
    - The second list contains elements to be considered with a factor -1 ("backwards" permutations)
    - Note that the second list may be empty if no elements are to be subtracted (i.e. no Levi-Civita)
    """

    iso_f = _iso_f_element_recurse(kron, lc, [[['dummy' for i in range(n)]], []])

    return [[tuple(i) for i in iso_f[0]], [tuple(i) for i in iso_f[1]]]


def get_iso_mat(n: int):
    """
    Get the matrix M used in orientational averaging between macroscopic and microscopic vectors (here tabulated)

    n: Integer: Orientational average rank parameter

    Returns: The matrix M
    """

    if n == 2:
        return np.array([[1.0]]) / 3.0

    elif n == 3:
        return np.array([[1.0]]) / 6.0

    elif n == 4:

        return np.array([
            [ 4, -1, -1],
            [-1,  4, -1],
            [-1, -1,  4]
        ])/30.0

    elif n == 5:

        return np.array([
            [ 3, -1, -1,  1,  1,  0],
            [-1,  3, -1, -1,  0,  1],
            [-1, -1,  3,  0, -1, -1],
            [ 1, -1,  0 , 3, -1,  1],
            [ 1,  0, -1, -1,  3, -1],
            [ 0,  1, -1,  1,  -1, 3]
        ])/30.0

    elif n == 6:

        return np.array([
            [ 16, -5, -5, -5,  2,  2, -5,  2,  2,  2,  2, -5,  2,  2, -5],
            [ -5, 16, -5,  2, -5,  2,  2,  2, -5, -5,  2,  2,  2, -5,  2],
            [ -5, -5, 16,  2,  2, -5,  2, -5,  2,  2, -5,  2, -5,  2,  2],
            [ -5,  2,  2, 16, -5, -5, -5,  2,  2,  2, -5,  2,  2, -5,  2],
            [  2, -5,  2, -5, 16, -5,  2, -5,  2, -5,  2,  2,  2,  2, -5],
            [  2,  2, -5, -5, -5, 16,  2,  2, -5,  2,  2, -5, -5,  2,  2],
            [ -5,  2,  2, -5,  2,  2, 16, -5, -5, -5,  2,  2, -5,  2,  2],
            [  2,  2, -5,  2, -5,  2, -5, 16, -5,  2, -5,  2,  2,  2, -5],
            [  2, -5,  2,  2,  2, -5, -5, -5, 16,  2,  2, -5,  2, -5,  2],
            [  2, -5,  2,  2, -5,  2, -5,  2,  2, 16, -5, -5, -5,  2,  2],
            [  2,  2, -5, -5,  2,  2,  2, -5,  2, -5, 16, -5,  2, -5,  2],
            [ -5,  2,  2,  2,  2, -5,  2,  2, -5, -5, -5, 16,  2,  2, -5],
            [  2,  2, -5,  2,  2, -5, -5,  2,  2, -5,  2,  2, 16, -5, -5],
            [  2, -5,  2, -5,  2,  2,  2,  2, -5,  2, -5,  2, -5, 16, -5],
            [ -5,  2,  2,  2, -5,  2,  2, -5,  2,  2,  2, -5, -5, -5, 16]
        ])/210.0

    else:

        raise ValueError('Unsupported get_iso_mat order:', n)

def get_general_polarization_averaging_expression(rank: int, laser_pol: tuple[float] | list[float]) -> dict:
    """
    Get the arrays of indices to be summed and a prefactor of the averaging expression
    Functioning for non-electric dipole polarization properties not investigated/supported

    rank: Integer: The rank of the orientational average. For electric dipole polarization properties, the rank is
    certainly equal to the number of ranks underlying the laser polarization term. NOTE: There might be further issues
    to consider for non-dipole approximation operators and so I keep the rank argument for now, noting that it might
    be found redundant after this consideration.

    laser_pol: Tuple or list of floats: The "laser polarization" term: A term of the form A * f from JCP 67, 5026.
    Concerns the "macroscopic" part of the averaging and is an experiment-specific (pulse-set-up-specific) quantity.

    The purpose of this routine is to determine which elements of a "microscopic" tensor w.r.t "molecular axes" must
    be combined (and with which coefficients) to form the appropriate orientational average combination under the extant
    polarization setup of the experiement; i.e., in the contraction A * f * M * g * P (see JCP 67, 5026), form the
    product A * f * M * g expressed a linear combination of elements of rank N tensor P over Cartesian axis elements.
    A routine possessing P can then assemble the finished average by evaluating this linear combination.

    Returns: A dictionary {Component tuple 1: coefficient, Component tuple 2: coefficient, ...}
    """

    # 1: Fails:
    # Fail if the order is > 6
    if rank > 6:
        raise ValueError('Averaging ranks > 6 not supported')
    elif rank < 2:
        raise ValueError('Averaging ranks < 2 not valid')

    # 2: Get M, g (f)

    iso_mat_m = get_iso_mat(rank)
    iso_vec_f = get_iso_f(rank)

    # 3. Form the linear combination recipe dot(A * f, M * g)

    linear_combination = {}

    for i in range(len(iso_vec_f)):
        for j in range(len(iso_vec_f)):

            # Elements for addition
            for k in iso_vec_f[j][0]:

                # If already registered, update coefficient
                if k in linear_combination:
                    linear_combination[k] += laser_pol[i] * iso_mat_m[i, j]

                # Otherwise make new entry
                else:
                    linear_combination[k] = laser_pol[i] * iso_mat_m[i, j]

            # Elements for subtraction
            for k in iso_vec_f[j][1]:

                # If already registered, update coefficient
                if k in linear_combination:
                    linear_combination[k] -= laser_pol[i] * iso_mat_m[i, j]

                # Otherwise make new entry
                else:
                    linear_combination[k] = -1.0 * laser_pol[i] * iso_mat_m[i, j]

    # Prune zero elements
    marked_for_deletion = []

    for i in linear_combination:
        if linear_combination[i] == 0.0:
            marked_for_deletion.append(i)

    for i in marked_for_deletion:
        del linear_combination[i]

    return linear_combination