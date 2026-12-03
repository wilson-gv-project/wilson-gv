from wilson_suite.wilson_derive.response_terms import VibPerturbedTerm
from wilson_suite.wilson_experiment.indep_vars_and_axes import (
    IndependentVariableSet,
    SpectralAxis,
    SpectralAxisSet,
    SignedPulseTuple
)

# --------- VibPerturbedTerm and related
def show_term_latex(term: VibPerturbedTerm, part_of_term: str | None = None, output=False):
    """
    part_of_term: 'res', 'coeff', 'props', 'freqterms'
    """
    res_conditions_denom = ''.join([rc.to_latex() for rc in term.res])
    if res_conditions_denom == '':
        res_conditions_str = ''
    else:
        res_conditions_str = rf'\frac{{1}}{{{res_conditions_denom}}}'

    coefficients_str = rf'\frac{{{term.coeff.numerator}}}{{{term.coeff.denominator}}}'
    properties_str = ''.join([p.to_latex() for p in term.props])

    freqterms_denom = ''.join([rf'\omega_{{{vd.to_latex()}}}' for vd in term.freqterms])
    if freqterms_denom == '':
        freqterms_str = ''
    else:
        freqterms_str = rf'\frac{{{1}}}{{{freqterms_denom}}}'

    if part_of_term is not None:
        if part_of_term == 'res':
            return res_conditions_str
        elif part_of_term == 'coeff':
            return coefficients_str
        elif part_of_term == 'props':
            return properties_str
        elif part_of_term == 'freqterms':
            return freqterms_str
    else:
        return coefficients_str + freqterms_str + properties_str + res_conditions_str

# FIXME: rm until EOF once tutorial, test data obtainment is done

def make_SpectralAxisSet(axes_set_dict: dict[str,list[tuple]]) -> SpectralAxisSet:
    """
    axes_set_dict: {'A': [-1], 'B': [-1, 2]} - lists are sufficient here because each element of the list will be in a SignedPulseTuple

    """
    axes = tuple(SpectralAxis(label=label, var_set=make_IndependentVariableSet(vars)) for label, vars in axes_set_dict.items())
    return SpectralAxisSet(axes=axes)

def make_IndependentVariableSet(pulse_refs_tuples: list) -> IndependentVariableSet:
    return IndependentVariableSet(var_set=tuple(SignedPulseTuple(pulse_refs=(t,)) for t in pulse_refs_tuples))