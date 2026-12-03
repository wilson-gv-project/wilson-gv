from dataclasses import dataclass

# FIXME: Probably rm all once tutorial files and test term obtainment updated

@dataclass
class SignedPulseTuple:
    """
    Class to represent a collection of signed references to pulse IDs. Applicable as a representation of an independent
    variable, but not limited to this.

    pulse_refs: A tuple of signed integer references to pulse IDs
    Example: For the independent variable -w1 + w2, a pulse_refs representation is (-1, 2)
    Example: For the phase-matching condition -k1 + k2 + k3, a pulse_refs representation is (-1, 2, 3)
    """

    pulse_refs: tuple

    def __post_init__(self):

        if not isinstance(self.pulse_refs, tuple):
            raise TypeError('pulse_refs must be a tuple of integers')

        else:
            for i in self.pulse_refs:
                if not isinstance(i, int):
                    raise TypeError('pulse_refs must be a tuple of integers')


@dataclass
class IndependentVariableSet:
    """
    Class to represent a group of independent variables.

    var_set: A tuple of SignedPulseTuple instances
    """

    var_set: tuple[SignedPulseTuple]

    def __post_init__(self):

        if not isinstance(self.var_set, tuple):
            raise TypeError('var_set must be a tuple of SignedPulseTuple instances')
        else:
            for i in self.var_set:
                if not isinstance(i, SignedPulseTuple):
                    raise TypeError('var_set must be a tuple of SignedPulseTuple instances')

        enc_ids = []

        for i in self.var_set:
            for j in i.pulse_refs:
                if j >= 0:
                    if not j in enc_ids:
                        enc_ids.append(j)
                    else:
                        raise ValueError('Pulse IDs must not repeat in variable set')
                else:
                    if not -1 * j in enc_ids:
                        enc_ids.append(-1 * j)
                    else:
                        raise ValueError('Pulse IDs must not repeat in variable set')


@dataclass
class SpectralAxis:
    """
    Class to represent a choice of spectral axis

    label: A string describing the name of this axis
    var_set: An IndependentVariableSet instance describing the independent variables making up this axis
    """

    label: str
    var_set: IndependentVariableSet

    def __post_init__(self):

        if not isinstance(self.label, str):
            raise TypeError('label must be a string')
        if not isinstance(self.var_set, IndependentVariableSet):
            raise TypeError('var_set must be an IndependentVariableSet instance')

@dataclass
class SpectralAxisSet:
    """
    Class to represent a full choice of spectral axes

    axes: A tuple of SpectralAxis instances. All axes must have different names
    """

    axes: tuple[SpectralAxis]

    def __post_init__(self):

        if not isinstance(self.axes, tuple):
            raise TypeError('axes must be a tuple of SpectralAxis instances')
        else:
            for i in self.axes:
                if not isinstance(i, SpectralAxis):
                    raise TypeError('axes must be a tuple of SpectralAxisSet instances')

        enc_names = []

        for i in self.axes:
            if not i.label in enc_names:
                enc_names.append(i.label)
            else:
                raise ValueError('All axes in set must have unique labels')


