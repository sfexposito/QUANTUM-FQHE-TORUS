"""Mathematical helpers used by the FQH Hamiltonian builders.

The fixed-particle-number tools in this module do not depend on Qiskit.  A
many-body basis state is stored as an integer bit mask: bit ``i`` is one when
orbital ``i`` is occupied.  The basis order intentionally matches the legacy
``reduce.states_with_requ_occ`` order so old and new calculations can be
compared entry by entry.
"""

from collections.abc import Iterable, Sequence
from numpy.typing import ArrayLike
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, permutations
from math import exp, lgamma, comb

import numpy as np
from scipy import sparse as sp


@dataclass(frozen=True)
class FixedParticleBasis:
    """Occupation-number basis for ``n_particles`` in ``n_orbitals``.

    Attributes
    ----------
    states
        Integer bit masks in the same order used by the legacy ``reduce``
        helper.  This makes a directly built matrix identical in ordering to
        ``reduce(...).reduce_matrix(full_matrix)``.
    index
        Mapping from an integer bit mask to its row/column in the reduced
        matrix.
    """

    n_orbitals: int
    n_particles: int
    states: tuple[int, ...] = field(init=False)
    index: dict[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        n_orbitals = int(self.n_orbitals)
        n_particles = int(self.n_particles)

        if n_orbitals != self.n_orbitals or n_orbitals < 0:
            raise ValueError("n_orbitals must be a non-negative integer.")
        if n_particles != self.n_particles or not 0 <= n_particles <= n_orbitals:
            raise ValueError(
                "n_particles must be an integer between 0 and n_orbitals."
            )

        # Descending orbital order reproduces the former binary-string order:
        # e.g. N=4, Ne=2 -> [12, 10, 9, 6, 5, 3].
        states = tuple(
            sum(1 << orbital for orbital in occupied)
            for occupied in combinations(range(n_orbitals - 1, -1, -1), n_particles)
        )
        object.__setattr__(self, "n_orbitals", n_orbitals)
        object.__setattr__(self, "n_particles", n_particles)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "index", {state: i for i, state in enumerate(states)})

    def __len__(self) -> int:
        return len(self.states)

    def occupation(self, basis_index: int) -> tuple[int, ...]:
        """Return the occupied orbital indices of one reduced basis vector."""

        state = self.states[basis_index]
        return tuple(i for i in range(self.n_orbitals) if state & (1 << i))


def _fermionic_action(state, action, orbital):
    """Apply one creation/annihilation action to an integer Fock state."""

    bit = 1 << orbital
    occupied = bool(state & bit)

    if action == "create":
        if occupied:
            return None
        new_state = state | bit
    elif action in {"annihilate", "annihilation"}:
        if not occupied:
            return None
        new_state = state ^ bit
    else:
        raise ValueError(
            f"Unknown fermionic action {action!r}; use 'create' or 'annihilate'."
        )

    # Moving the operator past every occupied lower orbital produces the
    # Jordan-Wigner/fermionic parity sign.
    parity = (state & (bit - 1)).bit_count() & 1
    return new_state, -1 if parity else 1


def apply_fermionic_monomial(state: int, operators: Iterable[tuple[str, int]], n_orbitals: int | None=None) -> tuple[int, int] | None:
    """Apply a fermionic monomial to a Fock state.

    ``operators`` are written in normal algebraic order, from left to right.
    For example, ``c†_p c†_q c_r c_s`` is represented by::

        (("create", p), ("create", q),
         ("annihilate", r), ("annihilate", s))

    The rightmost operator acts first.  The return value is
    ``(new_state, sign)`` or ``None`` when the monomial annihilates the state.
    """

    current = int(state)
    sign = 1

    for action, orbital in reversed(tuple(operators)):
        orbital = int(orbital)
        if orbital < 0 or (n_orbitals is not None and orbital >= n_orbitals):
            raise IndexError(f"Orbital index {orbital} is outside the basis.")

        result = _fermionic_action(current, action, orbital)
        if result is None:
            return None
        current, local_sign = result
        sign *= local_sign

    return current, sign


def build_fixed_particle_matrix(
    n_orbitals: int,
    n_particles: int,
    terms: Iterable[tuple[complex, Sequence[tuple[str, int]]]],
    *,
    sparse: bool=True,
    basis: FixedParticleBasis | None=None,
    atol: float=0.0,
) -> tuple[np.ndarray | sp.csr_matrix, FixedParticleBasis]:
    """Build a number-conserving fermionic operator directly in fixed ``N``.

    Parameters
    ----------
    terms
        Iterable of ``(coefficient, operators)`` pairs.  Each operator list
        follows the convention documented in :func:`apply_fermionic_monomial`.
    sparse
        Return a SciPy CSR matrix when true, otherwise a dense NumPy array.
    basis
        Optional compatible :class:`FixedParticleBasis` to reuse.

    Returns
    -------
    matrix, basis
        The operator matrix and the basis that defines its row/column order.
    """

    if basis is None:
        basis = FixedParticleBasis(n_orbitals, n_particles)
    elif (basis.n_orbitals, basis.n_particles) != (
        int(n_orbitals),
        int(n_particles),
    ):
        raise ValueError("The supplied basis is incompatible with the requested sector.")

    # Combine algebraically identical monomials before visiting the basis.
    # This is useful because different summation indices can generate the same
    # normal-ordered operator.
    aggregated = {}
    for coefficient, operators in terms:
        normalised_operators = tuple(
            (
                "annihilate" if action == "annihilation" else action,
                int(orbital),
            )
            for action, orbital in operators
        )
        aggregated[normalised_operators] = (
            aggregated.get(normalised_operators, 0.0) + complex(coefficient)
        )

    # Normal-ordered terms are grouped by their annihilation indices.  For a
    # basis state with N particles, only N!/(N-r)! keys can act for a rank-r
    # term.  This avoids scanning every Hamiltonian term for every state and is
    # the main speed-up for large fixed-N sectors.
    grouped_terms = {}
    fallback_terms = []
    for operators, coefficient in aggregated.items():
        if abs(coefficient) <= atol:
            continue
        if any(action not in {"create", "annihilate"} for action, _ in operators):
            raise ValueError("Fermionic actions must be 'create' or 'annihilate'.")

        creators = tuple(orbital for action, orbital in operators if action == "create")
        annihilators = tuple(
            orbital for action, orbital in operators if action == "annihilate"
        )
        if len(creators) != len(annihilators):
            raise ValueError(
                "A term changes particle number; it cannot be represented "
                "inside a fixed-particle-number sector."
            )
        if len(set(creators)) != len(creators) or len(set(annihilators)) != len(
            annihilators
        ):
            continue  # c_i c_i = c†_i c†_i = 0

        normal_ordered = tuple(action for action, _ in operators) == (
            ("create",) * len(creators) + ("annihilate",) * len(annihilators)
        )
        term = (coefficient, operators)
        if normal_ordered:
            grouped_terms.setdefault(len(annihilators), {}).setdefault(
                annihilators,
                [],
            ).append(term)
        else:
            fallback_terms.append(term)

    dimension = len(basis)

    if sparse:
        rows = []
        columns = []
        data = []
    else:
        matrix = np.zeros((dimension, dimension), dtype=np.complex128)

    for column, state in enumerate(basis.states):
        occupied = basis.occupation(column)
        candidate_terms = list(fallback_terms)
        for rank, terms_by_annihilators in grouped_terms.items():
            for annihilators in permutations(occupied, rank):
                candidate_terms.extend(terms_by_annihilators.get(annihilators, ()))

        for coefficient, operators in candidate_terms:
            result = apply_fermionic_monomial(
                state,
                operators,
                n_orbitals=basis.n_orbitals,
            )
            if result is None:
                continue

            output_state, sign = result
            row = basis.index.get(output_state)
            if row is None:
                raise ValueError(
                    "A term changes particle number; it cannot be represented "
                    "inside a fixed-particle-number sector."
                )

            value = coefficient * sign
            if sparse:
                rows.append(row)
                columns.append(column)
                data.append(value)
            else:
                matrix[row, column] += value

    if sparse:
        matrix = sp.coo_matrix(
            (data, (rows, columns)),
            shape=(dimension, dimension),
            dtype=np.complex128,
        ).tocsr()
        matrix.sum_duplicates()
        if atol > 0 and matrix.nnz:
            matrix.data[np.abs(matrix.data) <= atol] = 0.0
        matrix.eliminate_zeros()

    return matrix, basis


@lru_cache(maxsize=None)
def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, j3: float, m3: float) -> float:
    """Numerical Clebsch-Gordan coefficient in the Condon-Shortley convention.

    This lightweight implementation covers integer and half-integer angular
    momenta and removes the need to construct symbolic SymPy objects inside the
    sphere Hamiltonian's innermost loop.
    """

    values = tuple(float(x) for x in (j1, m1, j2, m2, j3, m3))
    j1, m1, j2, m2, j3, m3 = values
    eps = 1e-10

    if any(abs(2 * x - round(2 * x)) > eps for x in values):
        raise ValueError("Angular momenta must be integers or half-integers.")
    if abs(m1 + m2 - m3) > eps:
        return 0.0
    if j1 < 0 or j2 < 0 or j3 < 0:
        return 0.0
    if abs(m1) > j1 + eps or abs(m2) > j2 + eps or abs(m3) > j3 + eps:
        return 0.0
    if j3 < abs(j1 - j2) - eps or j3 > j1 + j2 + eps:
        return 0.0
    if abs(j1 + j2 + j3 - round(j1 + j2 + j3)) > eps:
        return 0.0

    def log_factorial(x):
        if x < -eps or abs(x - round(x)) > eps:
            return None
        return lgamma(round(x) + 1)

    prefactor_arguments = (
        j3 + j1 - j2,
        j3 - j1 + j2,
        j1 + j2 - j3,
        j1 + j2 + j3 + 1,
        j3 + m3,
        j3 - m3,
        j1 - m1,
        j1 + m1,
        j2 - m2,
        j2 + m2,
    )
    logs = [log_factorial(x) for x in prefactor_arguments]
    if any(value is None for value in logs):
        return 0.0

    log_prefactor = 0.5 * (
        np.log(2 * j3 + 1)
        + logs[0]
        + logs[1]
        + logs[2]
        - logs[3]
        + sum(logs[4:])
    )

    k_min = int(round(max(0, j2 - j3 - m1, j1 + m2 - j3)))
    k_max = int(round(min(j1 + j2 - j3, j1 - m1, j2 + m2)))
    if k_min > k_max:
        return 0.0

    total = 0.0
    for k in range(k_min, k_max + 1):
        denominator_arguments = (
            k,
            j1 + j2 - j3 - k,
            j1 - m1 - k,
            j2 + m2 - k,
            j3 - j2 + m1 + k,
            j3 - j1 - m2 + k,
        )
        denominator_logs = [log_factorial(x) for x in denominator_arguments]
        if any(value is None for value in denominator_logs):
            continue
        total += (-1.0 if k & 1 else 1.0) * exp(-sum(denominator_logs))

    value = exp(log_prefactor) * total
    return 0.0 if abs(value) < 1e-15 else value


class order_and_expand:
    """Legacy helpers for lifting reduced eigenvectors to the full space."""

    def __init__(self, states: np.ndarray, energies: np.ndarray, original_dim: int) -> None:
        self.states = states
        self.energies = energies
        self.original_dim = original_dim

    def sorted(self) -> tuple[np.ndarray, np.ndarray]:
        """Return energies in ascending order with the matching columns of eigenvectors."""
        sort_indexes = np.argsort(self.energies)
        return self.energies[sort_indexes], self.states[:, sort_indexes]

    def amplified_basis_full(self, st_occ: Sequence[int]) -> np.ndarray:
        """Embed sorted reduced eigenvectors into full-space rows given by the occupation masks."""
        amp_basis_eig = np.zeros(
            (2**self.original_dim, 2**self.original_dim),
            dtype="complex128",
        )
        reduced_basis = self.sorted()[1]
        for i in range(len(reduced_basis)):
            amp_basis_eig[:, i][st_occ] = reduced_basis[:, i]
        return amp_basis_eig

    def operate_full(self, op: np.ndarray, st_occ: Sequence[int]) -> np.ndarray:
        # Import lazily so fixed-N classical calculations do not require Qiskit.
        """Apply a full-space operator to the expanded eigenvectors."""
        from .utiles import expected_val

        st_ordered = self.amplified_basis_full(st_occ=st_occ)
        eigen_full = []
        for state_idx in range(st_ordered.shape[1]):
            state = st_ordered[:, state_idx]
            eigenval = expected_val(state=state, op=op).round(6)
            eigen_full.append(eigenval)
        return np.array(eigen_full, dtype="complex128")


class reduce:
    """Backward-compatible full-matrix reduction helper.

    New calculations should prefer ``Haldane(...).build(representation='fixed_n')``
    or the corresponding torus method, which never allocates the full matrix.
    """

    def __init__(self, occ: int = 2, N: int = 2) -> None:
        self.occ = occ
        self.N = N

    def states_with_requ_occ(self) -> list[int]:
        """Return the ordered integer masks in the fixed-occupancy basis."""
        return list(FixedParticleBasis(self.N, self.occ).states)

    def reduce_matrix(self, matrix: np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
        """Select the rows and columns belonging to the fixed-occupancy basis."""
        indices = self.states_with_requ_occ()
        if sp.issparse(matrix):
            return matrix[indices, :][:, indices]
        return np.asarray(matrix)[np.ix_(indices, indices)]

    def with_zeros(self, matrix: np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
        """Mask matrix elements outside the selected particle-number sector."""
        matrix = np.array(matrix, copy=True)
        indices = self.states_with_requ_occ()
        mask = np.zeros(matrix.shape, dtype=bool)
        mask[np.ix_(indices, indices)] = True
        matrix[~mask] = 0
        return matrix

class Ky_from_state:

    """Compute the torus magnetic-momentum distribution of a pure state.

    Parameters
    ----------
    state : array_like
        Full Qiskit vector or fixed-particle vector in FixedParticleBasis order.
    occ : int
        Particle number of the reduced basis.
    L : int
        Number of orbitals. Bit j contributes j to the momentum modulo L.

    Raises
    ------
    ValueError
        If the dimensions do not match either representation."""
    def __init__(self, state: ArrayLike, occ: int, L: int) -> None:

        self.state = np.asarray(
            state,
            dtype=np.complex128
        ).reshape(-1)

        self.occ = occ
        self.L = L

        if not isinstance(L, int) or L <= 0:
            raise ValueError("L must be a positive integer.")

        if not isinstance(occ, int) or not 0 <= occ <= L:
            raise ValueError(
                f"occ must be an integer between 0 and L={L}."
            )

        full_dim = 2**L
        reduced_dim = comb(L, occ)
        state_dim = len(self.state)

        if state_dim == full_dim:
            basis_indices = np.arange(full_dim, dtype=int)

        elif state_dim == reduced_dim:
            basis_indices = np.asarray(
                reduce(
                    occ=occ,
                    N=L
                ).states_with_requ_occ(),
                dtype=int
            )

            if len(basis_indices) != reduced_dim:
                raise ValueError(
                    "The reduced basis dimension is inconsistent "
                    f"with comb({L}, {occ}) = {reduced_dim}."
                )

        else:
            raise ValueError(
                f"Inconsistent state dimension: received {state_dim}, "
                f"but expected either {full_dim} for the full Hilbert "
                f"space or {reduced_dim} for the N={occ} sector."
            )

        self.Ks_in_basis = np.asarray(
            [
                sum(
                    j * ((basis_index >> j) & 1)
                    for j in range(L)
                ) % L
                for basis_index in basis_indices
            ],
            dtype=int
        )

        if len(self.Ks_in_basis) != state_dim:
            raise ValueError(
                "The number of calculated basis sectors does not "
                "match the state dimension."
            )

    def K_weights(self) -> np.ndarray:

        """Return normalized probabilities indexed by magnetic momentum from zero through L-1."""
        norm = np.vdot(self.state, self.state).real

        if np.isclose(norm, 0.0):
            raise ValueError("The state has zero norm.")

        probabilities = np.abs(self.state) ** 2 / norm

        return np.bincount(
            self.Ks_in_basis,
            weights=probabilities,
            minlength=self.L
        )

    def print_K_weights(self, decimals: int=6) -> None:

        """Print the normalized sector weights as percentages with the requested precision."""
        weights = self.K_weights()

        print("K_y sector weights:")

        for K, weight in enumerate(weights):
            print(
                f"K_y = {K}: "
                f"{100 * weight:.{decimals}f} %"
            )

        print(
            f"Total: {100 * weights.sum():.{decimals}f} %"
        )

def expand_states(states: ArrayLike, occ: int, N: int, *, sparse: bool=False, basis: FixedParticleBasis | None=None, max_dense_mb: float=512) -> np.ndarray | sp.csc_matrix:
    """
    Expand one or several fixed-particle-number states to the full Hilbert space.

    Parameters
    ----------
    states : ndarray
        Reduced eigenvector (D,) or eigenvectors (D, k).
    occ : int
        Number of particles.
    N : int
        Number of orbitals.
    sparse : bool
        Return sparse CSC matrix instead of dense ndarray.
    basis : FixedParticleBasis, optional
        Basis used for the reduced eigenvectors.
    max_dense_mb : int
        Maximum memory allocation for dense expansion.

    Returns
    -------
    ndarray or scipy.sparse.csc_matrix
        Expanded states with dimension 2**N.
    """

    if basis is None:
        basis = FixedParticleBasis(N, occ)
    elif (basis.n_orbitals, basis.n_particles) != (N, occ):
        raise ValueError("Basis is incompatible with N and occ")

    x = np.asarray(states, dtype=np.complex128)
    single = x.ndim == 1

    if x.ndim not in (1, 2):
        raise ValueError("states must have shape (D,) or (D, k)")

    if single:
        x = x[:, None]

    if x.shape[0] != len(basis):
        raise ValueError(
            f"Expected {len(basis)} reduced amplitudes, got {x.shape[0]}"
        )

    rows = np.asarray(basis.states, dtype=np.int64)
    n_full, k = 1 << N, x.shape[1]

    if sparse:
        out = sp.csc_matrix(
            (
                x.ravel(order="F"),
                np.tile(rows, k),
                np.arange(k + 1) * len(basis)
            ),
            shape=(n_full, k)
        )
        out.eliminate_zeros()
        return out

    if n_full * k * x.dtype.itemsize > max_dense_mb * 2**20:
        raise MemoryError("Dense expansion too large; use sparse=True")

    out = np.zeros((n_full, k), dtype=x.dtype)
    out[rows, :] = x

    return out[:, 0] if single else out

def fermionic_cyclic_shift_matrix(L: int, shift: int = 1) -> np.ndarray:
    """Return the dense many-body magnetic translation along x.

    Parameters
    ----------
    L : int
        Number of orbitals. Bit j encodes occupation of orbital j.
    shift : int
        Shift each occupied orbital by this amount modulo L.

    Returns
    -------
    numpy.ndarray
        Signed permutation of dimension 2**L. Reordering the shifted
        creation operators into ascending order supplies the fermionic sign.
    """
    dimension = 2**L
    shift_operator = np.zeros(
        (dimension, dimension),
        dtype=complex
    )

    for basis_index in range(dimension):
        occupied = [
            j for j in range(L)
            if (basis_index >> j) & 1
        ]

        shifted_occupied = [
            (j + shift) % L
            for j in occupied
        ]

        # Count inversions in the shifted list of occupied orbitals.
        inversions = sum(
            shifted_occupied[a] > shifted_occupied[b]
            for a in range(len(shifted_occupied))
            for b in range(a + 1, len(shifted_occupied))
        )

        fermionic_sign = (-1) ** inversions

        shifted_index = sum(
            1 << j for j in shifted_occupied
        )

        shift_operator[
            shifted_index,
            basis_index
        ] = fermionic_sign

    return shift_operator
