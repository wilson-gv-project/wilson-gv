import copy
import pytest

from wilson_suite.wilson_experiment.indep_vars_and_axes import (SignedPulseTuple,
                IndependentVariableSet, SpectralAxis, SpectralAxisSet)

def test_signed_pulse_tuple():

    # Construct SignedPulseTuple with tuple of signed pulse references
    pulse_refs = (-1, 2, 3)
    spt = SignedPulseTuple(pulse_refs)
    assert spt.pulse_refs == (-1, 2, 3)

    # pulse references must be a tuple
    pulse_refs = [-1, 2]
    with pytest.raises(TypeError):
        spt = SignedPulseTuple(pulse_refs)


def test_independent_variable_set():

    pulse_tuple_m1p2p3 = SignedPulseTuple((-1, 2, 3))
    pulse_tuple_p4m5 = SignedPulseTuple((4, -5))
    pulse_tuple_m1p6 = SignedPulseTuple((-1, 6))
    pulse_tuple_p1 = SignedPulseTuple((1,))

    ind_var_set = IndependentVariableSet((pulse_tuple_m1p2p3, pulse_tuple_p4m5))

    assert ind_var_set.var_set[0].pulse_refs == (-1, 2, 3)
    assert ind_var_set.var_set[1].pulse_refs == (4, -5)

    # Using list instead of tuple
    with pytest.raises(TypeError):
        ind_var_bogus = IndependentVariableSet([pulse_tuple_m1p2p3, pulse_tuple_p4m5])

    # Using tuple but elements are not SignedPulseTuple
    with pytest.raises(TypeError):
        ind_var_bogus = IndependentVariableSet(((-1, 2, 3), (4, -5)))

    # Repeating pulse refs
    with pytest.raises(ValueError):
        ind_var_bogus = IndependentVariableSet((pulse_tuple_m1p2p3, pulse_tuple_m1p6))

    # Repeating pulse refs (opposite sign)
    with pytest.raises(ValueError):
        ind_var_bogus = IndependentVariableSet((pulse_tuple_m1p2p3, pulse_tuple_p1))

def test_spectral_axis():

    axis_label = 'A'

    pulse_tuple_m1p2p3 = SignedPulseTuple((-1, 2, 3))
    pulse_tuple_p4m5 = SignedPulseTuple((4, -5))
    ind_var_set = IndependentVariableSet((pulse_tuple_m1p2p3, pulse_tuple_p4m5))

    axis = SpectralAxis(axis_label, ind_var_set)

    assert axis.label == 'A'
    assert axis.var_set.var_set[0].pulse_refs == (-1, 2, 3)
    assert axis.var_set.var_set[1].pulse_refs == (4, -5)

    # Axis label as integer
    with pytest.raises(TypeError):
        axis_bogus = SpectralAxis(1, ind_var_set)

    # var_set not IndependentVariableSet
    with pytest.raises(TypeError):
        axis_bogus = SpectralAxis(axis_label, ['bogus'])


def test_spectral_axis_set():

    pulse_tuple_m1p2p3 = SignedPulseTuple((-1, 2, 3))
    pulse_tuple_p4m5 = SignedPulseTuple((4, -5))

    ind_var_set_a = IndependentVariableSet((pulse_tuple_m1p2p3, pulse_tuple_p4m5))
    ind_var_set_b = IndependentVariableSet((pulse_tuple_p4m5,))

    axis_label_a = 'A'
    axis_label_b = 'B'

    axis_a = SpectralAxis(axis_label_a, ind_var_set_a)
    axis_b = SpectralAxis(axis_label_b, ind_var_set_b)

    axis_set = SpectralAxisSet((axis_a, axis_b))

    assert axis_set.axes[0].label == 'A'
    assert axis_set.axes[0].var_set.var_set[0].pulse_refs == (-1, 2, 3)
    assert axis_set.axes[0].var_set.var_set[1].pulse_refs == (4, -5)

    assert axis_set.axes[1].label == 'B'
    assert axis_set.axes[1].var_set.var_set[0].pulse_refs == (4, -5)

    # Repeating axis names
    with pytest.raises(ValueError):

        axis_b_bogus = SpectralAxis(axis_label_a, ind_var_set_b)
        axis_set_bogus = SpectralAxisSet((axis_a, axis_b_bogus))

    # axes not tuple
    with pytest.raises(TypeError):
        axis_set_bogus = SpectralAxisSet([axis_a, axis_b])

    # Malformed axes element
    with pytest.raises(TypeError):
        axis_set_bogus = SpectralAxisSet(('bogus', axis_b))

