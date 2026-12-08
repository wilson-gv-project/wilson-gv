from wilson_suite.wilson_derive.response_terms import VibPerturbedTerm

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