# GARD and warm-start circuit definitions

| Role | Release call | Reference and evidence |
|---|---|---|
| Original torus GARD layout | `fqhe_gard(N=6, occ=2, blocks=4, time_reversal=True)` | An archived local optimization notebook uses this call. It matches SI Fig. S1(a), with X gates at 0 and 5 and 20 angles. |
| Original sphere GARD layout | `fqhe_gard(N=7, occ=3, blocks=6, time_reversal=True)` | Reconstruction of SI Fig. S1(b), with X gates at 0, 3 and 6 and 36 angles. The layout is verified against the figure. The original sphere execution script is unconfirmed. |
| Root-initialized GARD | `fqhe_gard_torus(N=6, blocks=3, init_q=q, time_reversal=True)` | The local optimizations in SI V use fifteen angles. The occupied pairs are (0,3), (1,4) and (2,5) for q=0, 1 and 2, respectively. Their root momenta are 3, 5 and 1. |
| Scalable roots and transfers | `fqhe_gard_torus_scalable` and `build_parameterized_warm_start` | Larger cells use explicit root-dependent first-block edge orders. Transfer matches gate pairs within each block. Use `grouping="independent"` for two cells with distinct local parameters as in the q=1 refinement. |
| Composite bridges | `build_seeded_l6` and `componer_warm_starts` | The q=1 seed takes a caller-supplied vector. For no bridges use `cell.tensor(cell)` with a bound cell. The composer exposes one angle per boundary per block. |

All these calls preserve particle number. `time_reversal=True` selects the phase-fixed gate convention in the circuit builder. The flag describes that parametrization.

The initial entangling block follows the root. The following regular blocks use ascending even then ascending odd nearest-neighbor pairs, with barriers after each block under the default setting. In `fqhe_gard`, torus first-block left edges are 0, 4, 1, 3 and 2. Sphere first-block left edges are 0, 2, 1, 3, 5 and 4. Edges connect the numbered site to the next site. The RI-GARD first-block orders for q=0, 1 and 2 are (0,2,1,3,4), (1,3,2,0,4) and (2,4,3,1,0).

## Binding angles

Bind positional vectors in `circuit.parameters` order. Scalar parameter names sort lexicographically under the pinned Qiskit version, including two-digit subscripts. The three-block six-orbital circuit labels its first block 0 through 4 and subsequent gates 6 through 15. Use `vector_inicial` to turn a seed map keyed by actual `Parameter` objects into the positional vector.

The ordinary bridge uses `A(theta)`. The identity-initializable bridge appends `A(0)` before `A(theta)`, giving the product `A(theta) @ A(0)`. Therefore at zero angle the ordinary bridge applies a conditional sign, and the identity bridge recovers the no-bridge state. The logical candidate uses two A instructions for the latter. The SI describes the equivalent two-CNOT form. Compiled depth depends on target and layout.

The executed examples draw the original layouts, verify the local gates and bind synthetic vectors. The warm-start example exercises independent parameter transfer and both bridge types. [Original layouts](../examples/03_original_gard.ipynb) · [Warm starts](../examples/06_warm_starts.ipynb)
