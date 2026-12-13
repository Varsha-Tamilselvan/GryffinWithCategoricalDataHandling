# SimpleGryffin with mixed variable types

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

Bayesian optimization for experiments whose inputs are not all continuous, such as temperature together with a plate count or a choice of media. Built with NumPy, following the Phoenics, Gryffin and Chimera methods.

## Supported input types

| `kind` | Meaning | Definition |
|---|---|---|
| `continuous` (default) | Any value in a range | `low`, `high` |
| `discrete_range` | Any integer in a range | `low`, `high` |
| `discrete_set` | Only the listed numbers | `options` |
| `categorical` | Unordered labels, one-hot encoded | `options` |

## Installation

```bash
git clone https://github.com/Varsha-Tamilselvan/GryffinWithCategoricalDataHandling.git
cd GryffinWithCategoricalDataHandling
pip install -r requirements.txt
python example_run.py
```

## Usage

```python
from optimizer import SimpleGryffin

parameters = [
    {"name": "temperature", "kind": "continuous",     "low": 20.0, "high": 120.0},
    {"name": "num_plates",  "kind": "discrete_range", "low": 5,    "high": 20},
    {"name": "conc",        "kind": "discrete_set",   "options": [0.5, 1.0, 2.5]},
    {"name": "media",       "kind": "categorical",    "options": ["A", "B", "C"]},
]

objectives = [  # most important first
    {"name": "yield", "goal": "max", "tolerance": 0.2, "absolute": False},
    {"name": "cost",  "goal": "min", "tolerance": 0.2, "absolute": False},
]

opt = SimpleGryffin(parameters, objectives, {"sampling_strategies": 2})
proposals = opt.recommend(observations=[], num_proposals=2)
```

Run each proposal, add the measured targets to it, append it to `observations`, and call `recommend()` again.

## Project structure

| File | Role |
|---|---|
| `data_processing.py` | Cleaning, scaling and encoding of inputs |
| `chimera.py` | Combines several targets into one score |
| `surrogate.py` | Kernel-density model of the score |
| `acquisition.py` | Searches for the next experiment |
| `optimizer.py` | `SimpleGryffin`, the main interface |
| `example_run.py` | Demo with 7 continuous inputs and 5 targets |

## Related projects

- [Bayesian_Optimization](https://github.com/Varsha-Tamilselvan/Bayesian_Optimization): Multi-objective optimizer with a Bayesian neural network (PyTorch)
- [Gryffin](https://github.com/Varsha-Tamilselvan/Gryffin): Compact NumPy rebuild of the pipeline
- [Phoenix](https://github.com/Varsha-Tamilselvan/Phoenix): Adds acceptance-limit targets, replicates and diagnostics
