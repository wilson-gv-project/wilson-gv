[![Tests](https://github.com/wilson-gv-project/wilson-gv/actions/workflows/tests.yml/badge.svg)](https://github.com/wilson-gv-project/wilson-gv/actions/workflows/tests.yml)
[![License: LGPL-3.0-or-later](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)](COPYING.LESSER)

# Wilson-GV

Wilson is a Python package for simulation of vibrational wave-mixing spectroscopy under detuning from electronic resonance:
Its design goal is to derive expressions for contributions to spectral intensities in this category of experiments and
evaluate these as spectra, offering the opportunity for in-depth results analysis by access to the detailed data that results
from the structure and ab initio nature of its implementation.

## Key features

<!-- - Derivation of response function contribution expressions for vibrational wave-mixing spectroscopy experiments. -->

While some core functionality of Wilson is still under development, the list of current and intended features includes:  

- Define spectroscopic experiments via the `wilson-experiment` module in terms of parameters such as pulse configuration, detection method, phase-matching, and polarization
- Derive response function terms symbolically in an "order-open-ended" manner with configurable anharmonicity limits and automatic perturbation expansion via the `wilson-derive` module, 
- Parse force constants, molecular properties, and derivatives usable in the evaluation of the derived terms from the `Gaussian` and `CFOUR` quantum chemistry programs via the `CQCParse` package (external)
- Compute vibrational state energies across harmonic, VPT2, GVPT2, and DVPT2 regimes, with Fermi resonance detection
- Evaluate response function amplitudes for a large variety of experiments in scope numerically on multi-dimensional spectral grids via the `wilson-intensities` module, with localized evaluation near resonances and identification of which vibrational transitions produce resonant features in a given spectral region
- Render 1D and 2D spectra of the spectral results with versatile configuration options for rendering and figure styling
- Run the full symbolic-to-spectrum pipeline through a single simulation container utilizing the `wilson-main` module with built-in validation, diagnostics, and intermediate caching

### 🆕 New list [draft: the final list is decided in this PR]

- Response function evaluator: takes any list of response terms (`VibPerturbedTerm`) translated to
  spectrum axes.
- Orientational averaging: the molecular properties are averaged over all orientations of the
  molecule, for a chosen polarization of the pulses and the detector.
- Anharmonic vibrational states: VPT2, DVPT2 or GVPT2, with Fermi resonance detection
  (adapted from SpectroscPy).
- Traceable peaks: each peak links back to the terms and the mode index sets that produce it.
- Data from Gaussian 16 and CFOUR output files, read through `CQCParse`.
- Plots: 1D and 2D spectra on a log intensity scale.

### Workflow

🚧 empty

### ❓ Scopes - symbolic vs numerical [Symbolic and numerical parts]

![alt text](docs/images/2scopes_wilson.png)

| | Symbolic part | Numerical part |
|---|---|---|
| Answers | Which terms contribute to this experiment? | What spectrum do these terms give for this molecule? |
| Input | The experiment (pulses, detector, scans) and the highest anharmonic order | The terms, one molecule's data, a grid |
| Output | A list of terms, and the molecular properties they need | 1. Each resonance: its position on the frequency axes (cm<sup>-1</sup>), and the terms and mode index sets that add up to it<br>2. The response function on the grid: one complex amplitude per grid point; intensity = \|amplitude\|<sup>2</sup><br>3. Optional, after integration over the pulses: the detected signal at each scan point. The detector sets the form: one number (`'int'`), or a series over time (`'time'`) or frequency (`'freq'`) |
| Needs a molecule | No | Yes |
| Result valid for | Every molecule | One molecule, one choice of states, one grid |
| Packages | `wilson_experiment`, `wilson_derive`, `wilson_main` (`SimulationCore`) | `wilson_system`, `wilson_orientational_averaging`, `wilson_response_evaluate`, `wilson_integrate`, `wilson_analysis`; `wilson_main` (`WilsonSimulation`) runs these steps |

## Limitations

- **Anharmonic states computed by Wilson**: up to 3 quanta. Unlike Gaussian's GVPT2, Wilson's GVPT2
  treats Fermi resonances but not Darling–Dennison resonances. Unlike CFOUR's VPT2, Wilson's VPT2 does not remove near-resonant denominators. Wilson's states can therefore differ from the states in the files (methanol: up to
  35 cm<sup>-1</sup> against Gaussian, 225 cm<sup>-1</sup> against CFOUR). Compare spectra only within one anharmonic treatment.
- **Nearly equal state energies**: an energy denominator below 10 cm<sup>-1</sup> gives only a warning, although
  perturbation theory is not reliable there and the term can dominate the spectrum. A gap of 0 stops
  the evaluation.
- **Properties from several files**: Wilson does not check that a mode number means the same vibration
  in every file.
- **Static electronic properties**: no frequency dependence, so results hold only far from electronic
  resonance.
- **Orientational averaging**: electric-dipole interactions only, at most 6 including the detected field.
- **Line shape**: Lorentzian only.
- **Response function grid**: the response function is one dense complex `np.ndarray` over the full
  product grid of frequencies (every combination of the points along each axis), 16 bytes per point.
  500 points on each of 3 axes give 1.25 × 10<sup>8</sup> points: 2 GB for the result alone, and a few times more
  during the evaluation.
- **Plots**: 1D and 2D only.

## LLM use

Parts of Wilson-GV were written with help from an LLM (Claude Code, by Anthropic):
- @wlevand's code: wilson_response_evaluate, wilson_system and wilson_analysis (code and tests) were first
  written by hand, from 2023, and rewritten with LLM help in 2025-2026.
- @ringholm's code: 👤 [ringholm fills in].
- @wlevand's docs: the README sections Key features (new list), Scopes (table), Limitations, LLM use,
  Installation, Running the tests, How to cite, Authors, Code from other projects and License, and the release
  files (`CITATION.cff`, `.zenodo.json`, `CHANGELOG.md`, `setup.py`) were written with LLM help, then read and
  edited by hand.

The authors chose the design, reviewed the LLM's output, and are responsible for all code and text.
@wlevand's docstring and comment lines in @wlevand's packages (wilson_response_evaluate, wilson_system,
wilson_analysis) were read and checked by hand.

If you use an LLM for a contribution, say so in the pull request, and say which parts.

## Installation

Needs Python 3.12 or newer.

```
git clone https://github.com/wilson-gv-project/wilson-gv.git
cd wilson-gv
pip install .
```

`pip install .` also installs numpy, scipy, matplotlib and CQCParse, which reads Gaussian and CFOUR output
files (https://github.com/wilson-gv-project/CQCParse).

With conda: after `cd wilson-gv`, run these two lines before `pip install .`. The conda environment also
has Jupyter, for the notebooks in `examples/`.

```
conda env create -f environment.yml
conda activate wilson_gv
```

## Running the tests

```
pip install ".[dev]"
pytest src tests
```

## Quick start

🚧 Outdated: the code below does not run on the current version. It imports removed code and uses the old
`WilsonSimulation`.

The example below runs the full EVV pipeline for formaldehyde.
This example is also available in a Jupyter notebook form: [`examples/quick_start.ipynb`](examples/quick_start.ipynb).

### 1. Set up a vibrational N-wave mixing experiment

```python
import wilson_suite.wilson_experiment.experiment_abstractions as wexp
from wilson_suite.wilson_derive.derive import get_fully_enhanced_terms
from wilson_suite.wilson_utils.termdict_from_symb_term import derived_terms_flat

# Here: Three pulses at different times, all X axis ("vertically") polarized. Two of the pulses are in the IR range
# and one is in the UV/VIS range. Corresponds to an "EVV" 2D-IR experiment.
pulse_ir_1 = wexp.make_impulsive_gaussian_pulse(tc=50.0, pol=(1.0, 0.0, 0.0), id=1)
pulse_ir_2 = wexp.make_impulsive_gaussian_pulse(tc=100.0, pol=(1.0, 0.0, 0.0), id=2)
pulse_uvvis_1 = wexp.make_impulsive_gaussian_pulse(tc=120.0, pol=(1.0, 0.0, 0.0), cf_uv=0.072, id=3)
field = wexp.ElectricField(pulses=(pulse_ir_1, pulse_ir_2, pulse_uvvis_1))

# Set the detector to detect vertically polarized light with the wavevector -k1 + k2 + k3
detector = wexp.SpecDetector(
    detection_method='freq',
    wv_filter=[{1: -1, 2: 1, 3: 1}],
    detection_polarization=(1.0, 0.0, 0.0),
)

# Create the experiment instance
experiment = wexp.VibExperiment(field=field, detector=detector, scans=(), magn_conditions=((-1, 2),),)

# Derive the relevant contributing terms, here return data as "flat" list for ease of inspection
evv_terms = derived_terms_flat(get_fully_enhanced_terms(experiment), tolistonly=True)
```

### 2. Derive response function terms

Based on the experiment, derive the symbolic response function terms, then
translate them to your chosen spectral axis variables.

```python
import wilson_suite as ws
from wilson_suite.wilson_utils.builders import make_SpectralAxisSet

# Derive the relevant contributing terms, here return in default structure (ordered by anharmonicity)
terms = ws.derive.derive.get_fully_enhanced_terms(experiment=experiment)

# Make an axis choice using w_1 and (-w_1 + w_2) as the 2D spectrum axes, 
# and translate the contributing terms to these variables A and B 
axis_choice = make_SpectralAxisSet({'A': [1], 'B': [-1, 2]})
translated_terms = ws.derive.term_var_translate.translate_terms_to_axis_variables(terms, axis_choice)
```

### 3. Configure the simulation

```python
from wilson_suite.wilson_utils.wilson_data_obtainer import wilson_data_obtainer
from wilson_suite.wilson_analysis.render.render_utils import NormalizationType
from wilson_suite.wilson_intensities.amplitudes.spectrum_composition import SpectralWindow, Box

from importlib.resources import files
data_dir = files('wilson_suite').joinpath('data_for_tests')

# Create a WilsonSimulation instance and add the experiment and (translated to axes choice) terms as attributes
# WilsonSimulation object stores simulation parameters and supports the full workflow from input to evaluation and/or rendering result
sim = ws.main.workflow_abstractions.WilsonSimulation()
sim.addExperiment(experiment)
sim.addTerms(terms=translated_terms)

# Add a molecular system (here formaldehyde) and other related setup information (vibrational energy level regime
# and location of quantum chemical data to be used)
sim.addSystem(ws.main.abstractions.MolecularSystem(name='FORM', natoms=4))
vibana = ws.main.abstractions.VibAnaSetup(system=sim.system, regime='GVPT2', vibana_own_analysis='none')
sim.addVibAnaSetup(vibana)
sim.addPropEvalSetup(eval_uniform=ws.main.abstractions.DataOriginInfo(
    source_type='gaussian',
    lvl_theory='B3LYP',
    basis_set='cc-pVQZ',
    base_file_loc=data_dir / 'g16_formaldehyde_B3LYPcc_pVQZ.out',
))

# Add spectrum evaluation setup (lineshape parameter, evaluation dynamic range, spectral 
# grid resolution/evaluation window, and further rendering configuration (normalization type and output filename))
sim.addSpecEvalSetup(ws.main.spectrum_abstractions.SpecEvalSetup(
    ev_info=ws.main.spectrum_abstractions.EvaluationInfo(
        Gamma=4.7,
        Gamma_unit='cm-1',
        dynamic_range=500,
        grid_resolution={'A': 700, 'B': 700},
        spectral_window=SpectralWindow(box=Box({'A': (700., 3400.), 'B': (10., 3500.)})),
    ),
    rnd_info=ws.main.spectrum_abstractions.RenderingInfo(
        intensity_normalization_type=NormalizationType.LOG_RATIO,
        filename='evv_spectrum.svg',
    ),
))
```

### 4. Evaluate and render

```python
# Determine which quantum chemical properties are needed to evaluate the contributing terms, obtain them from the
# previously specified source, and specify normal mode inclusion regime
sim.setPropsAndMaxStateLvl()
sim.dressPropsWithSetup()

# [OPTIONAL] Inspect the data requests
data_requests = sim.requestData()
print("Properties needed for evaluation with DataOriginInfo:")
for name, origin in data_requests.items():
    print(f"  {name}  <-  {origin.source_type} {origin.lvl_theory}/{origin.basis_set}")

sim.getResults(obtainer=wilson_data_obtainer)
sim.vib_ana_setup.set_include_modes_list()

# Register the axis choice and the contributing terms "in terms of" this axis choice, then evaluate the spectral amplitudes
sim.axis_choice = axis_choice
sim.terms_in_axis_choice = translated_terms
sim.evaluate()

# Render the spectrum
sim.spec_eval_setup.rnd_info.style_config.figsize = (10, 10)
sim.render_spectrum(do_diagn=False)
# spectrum saved to evv_spectrum.svg
```

## How to cite

If you use Wilson-GV in your work, please cite it. GitHub's "Cite this repository" button gives the
reference from `CITATION.cff`.

## Authors

- **Vanda Le** ([ORCID 0009-0000-2742-1540](https://orcid.org/0009-0000-2742-1540)) wrote the Wilson code in
  this repository from 2023, starting with the evaluation and plotting of 2D EVV spectra. Later wrote:
  - `wilson_response_evaluate`: numerical evaluation of response function terms on spectral grids;
  - `wilson_system`: molecular data and vibrational state energies (harmonic, VPT2, DVPT2, GVPT2), with Fermi
    resonance detection; the VPT2 code builds on SpectroscPy (see "Code from other projects");
  - `wilson_analysis`: rendering of 1D and 2D spectra;
  - CQCParse (external package): reading of Gaussian and CFOUR output files;
  - the tests for these packages, the CI test runs and the packaging and release files.
- **Magnus Ringholm** ([ORCID 0000-0002-3208-3627](https://orcid.org/0000-0002-3208-3627)): 👤 <ringholm's part>

## Code from other projects

`wilson_system/anharmonic_treatment/vpt2.py` is adapted from
[SpectroscPy](https://gitlab.com/kdu002/SpectroscPy) by K. O. H. M. Dundas, M. Ringholm, Y. Cornaton and
B. Ofstad (LGPL-3.0-or-later).

## License

Wilson-GV is licensed under the GNU Lesser General Public License, version 3 or later (LGPL-3.0-or-later):
see `COPYING.LESSER`. The LGPL builds on the GNU General Public License, whose text is in `COPYING`.

## Documentation

No comprehensive documentation for Wilson is yet available but is intended to be manifested both in terms of existing and future in-code comments,
tutorials and usage examples such as the one shown above 🔗 (needs Quick start), journal publication and in online technical document form.
