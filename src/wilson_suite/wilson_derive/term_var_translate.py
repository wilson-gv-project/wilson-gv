import copy
from wilson_suite.wilson_derive.response_terms import VibPerturbedTerm

def simple_term_axis_translation(term: VibPerturbedTerm, id_tuples_in_axis_vars: dict) -> VibPerturbedTerm:
    """
    Translate a term represented in terms of interaction IDs to axis variables

    term: VibPerturbedTerm to be translated

    id_tuples_in_axis_vars: Dictionary {(interaction ID tuple): [axis name(s)]}: Maps a in interaction ID tuple to
    a sum of axis variables, where a simple sum is implied, e.g. (1, 2, 3): ['A', 'B'] -> 1 + 2 + 3: 'A' + 'B'

    returns: return_term: The translated term
    """

    return_term = copy.deepcopy(term)

    # Walk through the resonance conditions and translate according to id_tuples_in_axis_vars
    for i in range(len(return_term.res)):

        new_pf = []

        for j in id_tuples_in_axis_vars[tuple(return_term.res[i].pf)]:

            new_pf.append(j)

        return_term.res[i].pf = copy.deepcopy(new_pf)

    return return_term