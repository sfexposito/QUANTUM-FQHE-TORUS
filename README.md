# Fractional quantum Hall variational circuits

[![DOI](https://zenodo.org/badge/github/1481928877.svg)](https://doi.org/10.5281/zenodo.24836610)

Construct Haldane pseudopotentials on the sphere and periodic torus, diagonalize fixed-particle sectors, and optimize number-conserving circuits. The notebooks cover ideal statevectors, finite-shot Aer, IBM Quantum configuration, and RI-GARD warm starts.

## Install

Use CPython 3.13. From the repository root, create a virtual environment and install the package.

```bash
python3.13 -m venv .venv
. .venv/bin/activate
pip install .
```

With uv, use `uv venv --python 3.13`, activate `.venv` as above, and run `uv pip install .`. For editable use, replace the install command with `pip install -e .` or `uv pip install -e .`. Standard installation includes Aer, circuit drawing, Matplotlib, and Jupyter. Check the installed package from another directory with `python -c "from FQHE import Haldane_torus, VQD"`.

## Compute a torus spectrum

```python
import numpy as np
from FQHE import Haldane_torus

orbitals = 6
kappa = np.sqrt(2 * np.pi / orbitals)
scale = 2 * (8 / np.pi)**0.25 * kappa**1.5
model = Haldane_torus(L=orbitals, VV=scale, kappa=kappa)
matrix = model.build(representation="fixed_n", n_particles=2, sparse=False)
energies = np.linalg.eigvalsh(matrix)
print(energies[:4].round(6))
```

The two-electron sector contains 15 masks. The three ground-state energies vanish to numerical precision and the first excitation is 0.703032 in the chosen units. `model.basis.states` gives the orbital masks in matrix order.

Use `FQHE.VQD` for new optimizations. With `k=1` and additional penalties disabled it minimizes the ground-state energy, the VQE objective. With `k>1` it targets sequential states using deflation. The standalone `FQHE.VQE` class is deprecated and retained for historical scripts. This applies to the class. VQE remains the ground-state algorithm.

The validated VQD optimizers are **COBYLA** through SciPy and **SPSA** through Qiskit Optimization. Choose them with `method="COBYLA"` or `method="SPSA"`. Other SciPy method names are passed through to SciPy. [Optimizer options](docs/api.md#classical-optimizers)

## Notebooks

From the repository root, run `jupyter lab examples` and choose the installed Python kernel. To run every notebook with an independent kernel, use `python examples/run_notebooks.py`. The IBM Quantum notebook starts with hardware activation disabled.

| Notebook | Objective | Mode | IBM credentials | QPU usage | Reference |
|---|---|---|---|---|---|
| [Sphere Hamiltonian](examples/01_sphere_hamiltonian.ipynb) | Diagonalize the 3-electron sphere and color the spectrum by angular momentum | Local exact diagonalization | No | None | Manuscript III B, Fig. 1 |
| [Periodic torus](examples/02_torus_hamiltonian.ipynb) | Diagonalize momentum blocks and verify the ground states by orbital relabeling | Local exact diagonalization | No | None | Manuscript III A, Fig. 1; SI I, V C |
| [Original GARD and RI-GARD](examples/03_original_gard.ipynb) | Draw the sphere and torus layouts and bind angles in circuit order | Local circuits and statevectors | No | None | SI II, Fig. S1, V A |
| [Statevector VQE and VQD](examples/04_vqe_vqd.ipynb) | Run separate COBYLA and SPSA examples with one state by default | Local statevector | No | None | Manuscript IV; SI III C, IV |
| [Aer optimization](examples/05_aer_optimization.ipynb) | Calibrate and optimize the original torus circuit with finite shots | AerSimulator via Runtime local mode | No | None | SI II B, III C |
| [RI-GARD warm starts](examples/06_warm_starts.ipynb) | Target momentum and refine two-cell circuits with ordinary and identity bridges | Local statevector with simulated sampling | No | None | SI V–VI |
| [Mitigation and analysis](examples/07_mitigation_and_analysis.ipynb) | Configure TREX/ZNE and analyze synthetic estimates, ZEPE and uncertainties | Local statevector and synthetic data | No | None | SI III E, VII |
| [IBM Quantum optimization](examples/08_ibm_quantum_optimization.ipynb) | Configure a Runtime backend, benchmark, calibrate, optimize, and replay optimized angles | Offline setup by default, IBM Quantum when enabled | Only for a live run | Possible when enabled | Manuscript IV–V; SI II B, III C–D |

For development tests, install with `pip install '.[test]'` or `uv pip install '.[test]'`, then run `python -m pytest -q`. See the scientific conventions and protocol details in the guides. [Reproduction guide](docs/reproduction.md) · [Ansatz definitions](docs/ansatzes.md) · [API and conventions](docs/api.md)

## Citation and distribution

This software accompanies the manuscript *Variational Reconstruction of Fractional Quantum Hall Manifolds on Quantum Hardware*.

If you use this software in your research, please cite the software archived on [Zenodo](https://doi.org/10.5281/zenodo.24836610). Citation metadata are provided in [CITATION.cff](CITATION.cff).

The associated experimental dataset is deposited in the [DIPC Data Repository](https://doi.org/10.82518/KI0FVE).

This software is distributed under the [MIT License](LICENSE).
