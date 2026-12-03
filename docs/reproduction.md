# Reproduction guide

A standard package install provides the dependencies for the notebooks. Each quick run uses local data and an independent kernel. Historical hardware result reproduction is outside the release target.

| Paper result or method | Recipe | Inputs and expected result |
|---|---|---|
| Manuscript Fig. 1, sphere | [Sphere](../examples/01_sphere_hamiltonian.ipynb) | Seven orbitals, three electrons, `Haldane(j0=3, L=5, VV=1.0)`. ED gives a single ground state with angular momentum zero and a first excited multiplet with gap 1.571429 and angular momentum squared 12. |
| Manuscript Fig. 1, torus | [Torus](../examples/02_torus_hamiltonian.ipynb) | Six orbitals, two electrons, square torus. Exact diagonalization of the momentum blocks gives ground sectors K=1,3,5 and a first gap of 0.703032. Orbital relabeling and a Z correction connect the three ED ground states. |
| SI II, GARD layout | [Original GARD](../examples/03_original_gard.ipynb) | Twenty angles on six orbitals and 36 on seven, with the original root occupation and block order. The example uses synthetic bindings. |
| Manuscript IV–V and SI III–IV, optimization and state analysis | [Statevector](../examples/04_vqe_vqd.ipynb) · [Aer](../examples/05_aer_optimization.ipynb) · [IBM Quantum](../examples/08_ibm_quantum_optimization.ipynb) | Ground/excited-state optimization, overlap deflation, sampled momentum penalty, calibration sequences and degenerate-subspace analysis. Use shot counts, transpilation and calibration appropriate to the target. |
| SI V and Table S5, RI-GARD | [Warm starts](../examples/06_warm_starts.ipynb) | Three phase-fixed blocks at L=6. Optimize energy with COBYLA, then use SPSA with momentum weight 0.5 and 1024 shots. Average the final 100 iterations and count success when E≤0.05 and target weight≥0.95. The inspected runs used a 2000-iteration COBYLA budget and 1000 SPSA iterations, with ten runs per root and an additional 30 for q=1. |
| SI VI, Tables S6–S7, no-bridge composition | [Warm starts](../examples/06_warm_starts.ipynb) | Bind a pair of identical six-orbital seed circuits and take their tensor product. Compare the resulting state in the twelve-orbital four-electron basis to the ED ground subspace. At fillings of one third the reduced state dimensions are 15 and 495. To repeat the random protocol, draw 1000 independent angle vectors per architecture uniformly on [−π, π]. Use the 20-angle original GARD layout or the 15-angle q=1 RI-GARD layout, and bind the same vector to both cells in each trial. |
| SI VI, Fig. S7 and Table S8, refinement | [Warm starts](../examples/06_warm_starts.ipynb) | Use two q=1 cells, 30 independent local angles and three bridge angles on the pair (5,6). Initialize bridges to zero and vary local and bridge parameters. The reference protocol uses ten seeds per bridge type, 1000 SPSA iterations per run and no momentum penalty. Historical seeds and complete refinement traces remain pending. |
| SI III E and VII, mitigation | [Mitigation and analysis](../examples/07_mitigation_and_analysis.ipynb) | The notebook illustrates extrapolation and uncertainty propagation with synthetic values. Historical circuit-specific QEP calculation and Runtime fitter output are unavailable. |

## Sphere normalization

The implementation multiplies its fully ordered two-body sum by `VV`. In the convention of Eq. (14), V₁=2VV, so `VV=0.5` represents the conventionally normalized unit-strength pseudopotential. The reported computational setup uses `VV=1`, giving the first gap, spectral range and nonidentity coefficient norm of 1.571429, 4.666667 and 24.997112, respectively, in agreement with Table III and SI Eq. S36. The rescaling preserves eigenprojectors, angular momentum and Pauli measurement groups.

## Runtime and data

The quick notebooks use statevectors, a local Aer backend and short optimizer runs. The IBM Quantum notebook runs locally by default and exposes a separate user-activated hardware mode. A full fixed-occupancy sector has dimension `binomial(L, Ne)`. Dense ED stores a matrix of the square of that dimension. The full-qubit path stores statevectors of length `2**L`. Choose the direct sparse representation when a larger ED calculation needs only the low spectrum.

The paper's device workflow used optimization level 3, 1024 shots per optimization circuit and 2048 per circuit for the final mitigation analysis as described in the SI. The snapshot's separate `zne_last` helper requests 4096 shots for its final point. The examples create shot options locally and illustrate where an authorized Runtime session would be configured.

To reuse an authorized optimization archive, record the geometry, Hamiltonian scale, root and layer settings, ordered parameter names, per-run seed, calibration schedules and optimizer settings. Store parameters or histories in a portable text or array format. Provide the parameter values in circuit order and keep measurement basis, counts, uncertainties and any shots or noise factors with each estimate. The examples supply synthetic angles and data for these interfaces.
