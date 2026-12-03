# API and conventions

| API | Use |
|---|---|
| `FQHE.Haldane(j0, L, VV, verbose=False)` | Sphere pseudopotential. `j0=S` fixes the orbital count to `2*S+1`. Here `L` is pair angular momentum `J`. For V₁, choose `J=2*S-1`. |
| `FQHE.Haldane_torus(L, VV, kappa=1, ...)` | Periodic torus with `L` orbitals. `VV` is the prefactor of each periodized factor η. For the square torus use `kappa=sqrt(2*pi/L)` and the scale in the torus notebook. |
| `FQHE.utils.mathematics.FixedParticleBasis` and `expand_states` | Access direct-sector occupation masks and embed ED eigenvectors in the full qubit space. `reduce` preserves the legacy basis ordering. |
| `FQHE.T_operator` and `FQHE.utils.mathematics.fermionic_cyclic_shift_matrix` | Magnetic translation along y is diagonal and resolves `K=Σ j n_j mod L`. The many-body x translation applies a cyclic orbital shift with the fermionic sign. |
| `FQHE.K_penalty` and `FQHE.utils.mathematics.Ky_from_state` | Build the squared difference from a target translation phase, or compute normalized weights in the discrete magnetic-momentum sectors. |
| `FQHE.Jordan_Wigner_map.angular_momentum.double_particle_angular_momentum(...).L2()` | Build sphere total angular momentum squared in units of `hbar**2`. Supply `l=S` and `N=2*S+1`. |
| `FQHE.VQE` and `FQHE.VQD` | Use VQD for local and hardware optimizations. With k=1 and penalties disabled it minimizes energy. With k>1 it performs sequential deflation. The standalone VQE class is deprecated for new code. |

Call either Hamiltonian's `build(matrix=False)` for the full Jordan–Wigner `SparsePauliOp`. With `representation="fixed_n", n_particles=...`, `build` returns the fixed-occupancy matrix, as CSR by default and a dense array with `sparse=False`. Obtain its row and column order from `model.basis.states`. Bit j represents occupation of orbital j. Qiskit displays bit zero at the right of a bitstring or Pauli label. The sphere orbital j has projection `j-S`. Products of fermionic operators act right to left with the sign from occupied lower orbitals.

## Classical optimizers

| `method` | Validated VQD workflow | Meaning of `maxiter` |
|---|---|---|
| `"COBYLA"` | Gradient-free optimization through SciPy | Maximum objective evaluations per state. The progress bar shows the callback count against this budget. |
| `"SPSA"` | Stochastic optimization through Qiskit Optimization | Optimization iterations per state. |

Method names are case-insensitive. Other SciPy methods are forwarded to `scipy.optimize.minimize`. COBYLA and SPSA have release regression coverage. `bounds` applies to compatible SciPy methods. The pinned Qiskit SPSA ignores it.

With plain Runtime SPSA, request in-session calibration for new starts or provide a schedule. Supply `spsa_settings` to refine from a previously optimized vector. The standard SPSA callback records the objective at the updated vector. Choose `spsa_callback="termination"` to record the mean of the two perturbation costs around the pre-update vector, alongside the post-update angles. In that mode `history.energy` and `history.K_outside` contain `None` because those diagnostics were not measured at the post-update angles. Set the trust region with a Boolean or with a phase boundary in the plain SPSA path. For extended `spsa_options`, use the standard callback and set its own `trust_region` option.

## Starting points and diagnostics

Supply initial vectors as a sequence such as `params=[x0]`. The default optimizes from each supplied vector. Use `refine=False` for random starts. With `use_previous=True`, supplied vectors are reused unchanged unless marked for refinement with `refine=True` or a list of flags. Reused entries contain the stored vector and an empty optimization history.

`result.fun` can include deflation and momentum penalties. Re-evaluate the bound circuit against the Hamiltonian to obtain the energy. The SciPy history uses the energy from the evaluation matching the recorded vector and cost, when available.

Set `K_weight` to activate the sampled momentum penalty. VQD infers the target by summing the orbital indices of the consecutive leading X gates modulo the number of orbitals. Build the six-orbital RI-GARD circuit with `fqhe_gard_torus(N=6, blocks=3, init_q=q, time_reversal=True)`. The roots for `q=0`, `q=1` and `q=2` start with the repeated patterns `100`, `010` and `001`, giving target sectors 3, 5 and 1, respectively. The objective adds `K_weight` times the sampled probability outside that sector. The `K_penalty` function constructs a distinct phase-distance observable.

For a custom circuit, the same inference reads only the X gates before the first other instruction. You can override that inference by passing `target_momentum` to the VQD constructor.

Plain Runtime SPSA accepts `zne_last=True` with a `savefile` destination. When more than one state is calculated, each estimate has a state-number suffix.

The Runtime path takes Runtime primitive classes, an explicit backend and a pass manager. Optional estimator and sampler settings control shots and mitigation. With `do_benchmarking=True`, VQD runs device characterization in the hardware session before building the pass manager. AerSimulator works with the same Runtime primitive classes and runs locally. Use `VQD.calibrate_spsa` with a statevector solver to obtain offline schedules. Use `run(calibrate_spsa=True)` to calibrate within the backend execution workflow. [Statevector calibration](../examples/04_vqe_vqd.ipynb) · [Aer execution](../examples/05_aer_optimization.ipynb) · [Hardware setup](../examples/08_ibm_quantum_optimization.ipynb)

For the opt-in hardware example, configure a default IBM Quantum account in a trusted environment. The notebook calls `QiskitRuntimeService()` inside the hardware branch, which loads the saved default account. [IBM Quantum credential setup](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-credentials)
