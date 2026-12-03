from itertools import product

import numpy as np
from scipy.sparse import csr_matrix

from .mathematics import build_fixed_particle_matrix, clebsch_gordan
from qiskit.quantum_info import SparsePauliOp

from typing import Literal, TypeAlias

Representation: TypeAlias = Literal["full", "fixed_n"]

def _second_q_operators(n):
    """Load the Qiskit/Jordan-Wigner layer only when the full mode is used."""

    from ..Jordan_Wigner_map.second_q_ops import Second_q_operators

    return Second_q_operators(n=n)

def _qubit_terms(fermion_terms, n_orbitals):
    """Convert coefficient/operator tuples to Qiskit SparsePauliOp terms."""

    sq = _second_q_operators(n_orbitals)
    output = []

    for coefficient, operators in fermion_terms:
        qubit_term = None
        for action, orbital in reversed(operators):
            if action == "create":
                factor = sq.creation(i=orbital)
            else:
                factor = sq.annihilation(i=orbital)
            qubit_term = factor if qubit_term is None else factor.dot(qubit_term)
        output.append((coefficient * qubit_term).simplify())

    return output


def _sum_qubit_terms(terms, n_orbitals, simplify):
    if terms:
        hamiltonian = terms[0]
        for term in terms[1:]:
            hamiltonian = hamiltonian + term
    else:
        hamiltonian = 0.0 * _second_q_operators(n_orbitals).number_operator(i=0)

    return hamiltonian.simplify() if simplify else hamiltonian

def T_operator(L: int, atol: float=1e-12, matrix: bool = False) -> SparsePauliOp | np.ndarray:
    """Construct the discrete magnetic-translation operator along y.

    The operator is defined as

        T_y = exp(2πi Q_y / L),

    where

        Q_y = Σ_j j n_j.

    Since the fermionic number operators commute and satisfy n_j² = n_j,
    the exponential is evaluated exactly as

        T_y = Π_j [I + (exp(2πi j/L) - 1) n_j].

    Parameters
    ----------
    L
        Number of orbitals.
    matrix
        If False, return the operator as a ``SparsePauliOp``.
        If True, return its dense matrix in the full Hilbert space.
    atol
        Absolute tolerance used when simplifying Pauli coefficients.

    Returns
    -------
    SparsePauliOp or numpy.ndarray
        Magnetic-translation operator in Pauli or dense-matrix form.

    Raises
    ------
    ValueError
        If ``L`` is not a positive integer.
    """
    if not isinstance(L, int) or L <= 0:
        raise ValueError("L must be a positive integer.")

    sq = _second_q_operators(L)

    identity = SparsePauliOp.from_list([
        ("I" * L, 1.0)
    ])

    Ty = identity

    for j in range(1, L):

        n_j = sq.number_operator(i=j)
        phase = np.exp(2j * np.pi * j / L)

        factor = identity + (phase - 1.0) * n_j

        Ty = Ty.dot(factor).simplify(atol=atol)

    Ty.simplify(atol=atol)

    return Ty.to_matrix() if matrix else Ty

def K_penalty(
    Ty: SparsePauliOp,
    K_target: int,
    L: int,
    *,
    atol: float = 1e-12,
) -> SparsePauliOp:
    """Construct a Hermitian penalty enforcing momentum sector ``K_target``.

    The operator is

        C_K = (T_y - exp(2πiK/L) I)† (T_y - exp(2πiK/L) I)

            = 2I - exp(-2πiK/L) T_y
                 - exp(2πiK/L) T_y†.

    It is positive semidefinite and has eigenvalue zero in the target sector.

    Parameters
    ----------
    Ty
        Magnetic-translation operator as a ``SparsePauliOp``.
    K_target
        Target momentum sector, from 0 to L - 1.
    L
        Number of orbitals.
    atol
        Absolute tolerance used when simplifying Pauli coefficients.
    """
    if not isinstance(Ty, SparsePauliOp):
        raise TypeError("Ty must be a SparsePauliOp.")

    if not isinstance(L, int) or isinstance(L, bool) or L <= 0:
        raise ValueError("L must be a positive integer.")

    if Ty.num_qubits != L:
        raise ValueError(
            f"Ty acts on {Ty.num_qubits} qubits, but L={L}."
        )

    if not isinstance(K_target, int) or isinstance(K_target, bool):
        raise TypeError("K_target must be an integer.")

    if not 0 <= K_target < L:
        raise ValueError(
            f"K_target must be between 0 and {L - 1}."
        )

    if atol < 0:
        raise ValueError("atol must be non-negative.")

    identity = SparsePauliOp.from_list([("I" * L, 1.0)])
    phase = np.exp(2j * np.pi * K_target / L)

    penalty = (
        2.0 * identity
        - Ty * phase.conjugate()
        - Ty.adjoint() * phase
    )

    return (
        0.5 * (penalty + penalty.adjoint())
    ).simplify(atol=atol)

class Haldane:
    """Sphere interaction in a chosen two-particle angular-momentum channel.

    Parameters
    ----------
    j0 : float
        Single-particle angular momentum S, with 2S+1 orbitals ordered from -S to S.
    L : int
        Pair angular momentum J. For the V1 pseudopotential take J=2S-1.
    VV : float
        Coefficient multiplying the ordered-pair sum. See the sphere example for the normalization comparison.
    verbose : bool
        Print intermediate matrix elements when requested."""

    def __init__(self, j0: float, L: int, VV: float, verbose: bool=False) -> None:
        self.j0 = j0
        self.L = L
        self.VV = VV
        self.verbose = verbose
        self.basis = None

    @property
    def n_orbitals(self) -> int:
        """Return the number of sphere orbitals, 2S+1."""
        value = 2 * self.j0 + 1
        if abs(value - round(value)) > 1e-10 or value < 1:
            raise ValueError("j0 must be a non-negative integer or half-integer.")
        return int(round(value))

    def V(
        self,
        potential: float=1 / 3,
        m1: float=0,
        m2: float=0,
        m1p: float=0,
        m2p: float=0,
        j3: float=1,
        j1: float=5 / 2,
        j2: float=5 / 2,
        verbose: bool=False,
    ) -> float:
        """Two-body sphere matrix element in a fixed pair-angular-momentum channel."""

        total_m = m1 + m2
        total_mp = m1p + m2p
        if total_m != total_mp:
            return 0.0

        cg1 = clebsch_gordan(j1, m1, j2, m2, j3, total_m)
        cg2 = clebsch_gordan(j1, m1p, j2, m2p, j3, total_mp)

        if verbose and cg1 != 0 and cg2 != 0:
            print(m1, m2, m1p, m2p, 1, cg1, cg2)
        return potential * cg1 * cg2

    def _fermion_terms(self, verbose=False):
        projections = np.arange(-self.j0, self.j0 + 1, 1)
        indexes = {projection: i for i, projection in enumerate(projections)}
        terms = []

        if self.verbose:
            print(f"Number of orbitals/qubits: {self.n_orbitals}")
            print(f"Orbital mapping to m_i: {projections}")
            print(f"Pair angular-momentum channel: L = {self.L}")

        for m1, m2, m1p, m2p in product(projections, repeat=4):
            if abs(m1 + m2) > self.L or abs(m1p + m2p) > self.L:
                continue

            coefficient = self.V(
                potential=self.VV,
                m1=m1,
                m2=m2,
                m1p=m1p,
                m2p=m2p,
                j3=self.L,
                j1=self.j0,
                j2=self.j0,
            )
            if coefficient == 0:
                continue

            operators = (
                ("create", indexes[m1p]),
                ("create", indexes[m2p]),
                ("annihilate", indexes[m2]),
                ("annihilate", indexes[m1]),
            )
            terms.append((coefficient, operators))

            if verbose:
                print(
                    f"(m1,m2,m1',m2') = ({m1},{m2},{m1p},{m2p}), "
                    f"V = {coefficient}"
                )

        return terms

    def H_elements(self, verbose: bool=False) -> list[SparsePauliOp]:
        """Return the legacy Jordan-Wigner ``SparsePauliOp`` term list."""

        return _qubit_terms(self._fermion_terms(verbose=verbose), self.n_orbitals)

    def build(
        self,
        simplify: bool=True,
        matrix: bool=True,
        verbose: bool=False,
        representation: Representation ="full",
        n_particles: int | None=None,
        sparse: bool=True,
    ) -> SparsePauliOp | np.ndarray | csr_matrix:
        """Construct the qubit Hamiltonian or its fixed-particle-number restriction.

        Parameters
        ----------
        simplify : bool
            Simplify the sum of full-space Pauli terms.
        matrix : bool
            Return a matrix when true and a full-space SparsePauliOp when false.
        verbose : bool
            Print sphere matrix-element diagnostics.
        representation : {"full", "fixed_n"}
            Select the full qubit space or direct fermionic construction at fixed occupancy.
        n_particles : int, optional
            Required particle count for fixed_n. The row masks are available as model.basis.states.
        sparse : bool
            Select CSR or dense storage for fixed_n.

        Returns
        -------
        SparsePauliOp, numpy.ndarray or scipy.sparse.csr_matrix
            Hamiltonian in the requested basis.

        Raises
        ------
        ValueError
            If fixed_n is requested without a particle number or with matrix=False."""

        fermion_terms = self._fermion_terms(verbose=verbose)

        if representation == "fixed_n":
            if n_particles is None:
                raise ValueError("n_particles is required for representation='fixed_n'.")
            if not matrix:
                raise ValueError(
                    "matrix=False is only available in the full Qiskit representation."
                )
            self.H, self.basis = build_fixed_particle_matrix(
                self.n_orbitals,
                n_particles,
                fermion_terms,
                sparse=sparse,
                atol=0.0,
            )
            self.representation = "fixed_n"
            return self.H

        terms = _qubit_terms(fermion_terms, self.n_orbitals)
        hamiltonian = _sum_qubit_terms(terms, self.n_orbitals, simplify)
        self.H = hamiltonian.to_matrix() if matrix else hamiltonian
        self.basis = None
        self.representation = "full"
        return self.H

class Haldane_torus:
    """Periodized Haldane interaction on the torus.

    Parameters
    ----------
    L : int
        Number of orbitals. Orbital indices wrap modulo L.
    VV : float
        Prefactor of the periodized eta coefficient. The interaction contains products of two eta values.
    kappa : float
        Orbital spacing in magnetic-length units.
    verbose : bool
        Emit orbital and coefficient diagnostics.
    add_K_y : bool
        Add the historical momentum term used to resolve sectors in an ED calculation.
    K_factor : float, optional
        Coefficient of that term. The historical default when enabled is 1e-15."""

    def __init__(
        self,
        L: int,
        VV: float,
        kappa: float=1,
        verbose: bool=False,
        add_K_y: bool=False,
        K_factor: float | None=None,
    ) -> None:
        if int(L) != L or L < 1:
            raise ValueError("L must be a positive integer number of orbitals.")
        self.L = int(L)
        self.VV = VV
        self.kappa = kappa  # 2*pi/Lx in the convention used by this library.
        self.verbose = verbose
        self.eta = {}
        self.add_K_y = add_K_y
        if self.add_K_y:
            self.K_factor = 1e-15 if K_factor is None else K_factor
        self.v_terms = []
        self.basis = None

    def eta_k(self, m: float, max_z: int=1) -> float:
        """Evaluate the periodized relative-orbital coefficient with images from -max_z to max_z."""
        key = int(round(2 * m))  # exact integer key for half-integers

        if key in self.eta:
            return self.eta[key]

        ssum = 0.0
        for s in range(-max_z, max_z + 1):
            x = m + s * self.L
            ssum += x * np.exp(-self.kappa**2 * x**2)

        value = self.VV * ssum
        self.eta[key] = value
        return value

    def V(self, k: float, l: float) -> float:
        """Return the product of the two periodized relative-orbital coefficients."""
        return self.eta_k(k) * self.eta_k(l)

    def _fermion_terms(self):
        jrange = np.arange(0, self.L, 1 / 2)
        krange = np.arange(1 / 2, self.L / 2, 1 / 2)
        lrange = np.arange(1 / 2, self.L / 2, 1 / 2)

        if self.verbose:
            print(f"Range of j: {jrange}")
            print(f"Range of k: {krange}")
            print(f"Range of l: {lrange}")

        for m in krange:
            self.eta[int(2 * m)] = self.eta_k(m)
            if self.verbose:
                print(f"eta({m}) = {self.eta[int(2 * m)]}")

        if self.verbose:
            print(f"Number of orbitals/qubits: {self.L}")
            print(f"Orbital indices: {np.arange(self.L)}")

        terms = []
        self.v_terms = []

        for j, k, l in product(jrange, krange, lrange):
            m1 = (j + k) % self.L
            m2 = (j - k) % self.L
            m3 = (j - l) % self.L
            m4 = (j + l) % self.L

            if not all(m.is_integer() for m in (m1, m2, m3, m4)):
                continue

            coefficient = self.V(k, l)
            self.v_terms.append(coefficient)
            operators = (
                ("create", int(m1)),
                ("create", int(m2)),
                ("annihilate", int(m3)),
                ("annihilate", int(m4)),
            )
            terms.append((coefficient, operators))

            if self.verbose:
                print(
                    f"j={j}, k={k}, l={l}: "
                    f"({int(m1)},{int(m2)},{int(m3)},{int(m4)}), "
                    f"V={coefficient}"
                )

        if self.add_K_y:
            for j in range(self.L):
                terms.append(
                    (
                        self.K_factor * j,
                        (("create", j), ("annihilate", j)),
                    )
                )

        return terms

    def H_elements(self) -> list[SparsePauliOp]:
        """Return the legacy Jordan-Wigner ``SparsePauliOp`` term list."""

        return _qubit_terms(self._fermion_terms(), self.L)

    def build(
        self,
        simplify: bool=True,
        matrix: bool=True,
        representation: Representation ="full",
        n_particles: int | None=None,
        sparse: bool=True,
    ) -> SparsePauliOp | np.ndarray | csr_matrix:
        """Construct the qubit Hamiltonian or its fixed-particle-number restriction.

        Parameters
        ----------
        simplify : bool
            Simplify the sum of full-space Pauli terms.
        matrix : bool
            Return a matrix when true and a full-space SparsePauliOp when false.
        representation : {"full", "fixed_n"}
            Select the full qubit space or direct fermionic construction at fixed occupancy.
        n_particles : int, optional
            Required particle count for fixed_n. The row masks are available as model.basis.states.
        sparse : bool
            Select CSR or dense storage for fixed_n.

        Returns
        -------
        SparsePauliOp, numpy.ndarray or scipy.sparse.csr_matrix
            Hamiltonian in the requested basis.

        Raises
        ------
        ValueError
            If fixed_n is requested without a particle number or with matrix=False."""

        fermion_terms = self._fermion_terms()

        if representation == "fixed_n":
            if n_particles is None:
                raise ValueError("n_particles is required for representation='fixed_n'.")
            if not matrix:
                raise ValueError(
                    "matrix=False is only available in the full Qiskit representation."
                )
            self.H, self.basis = build_fixed_particle_matrix(
                self.L,
                n_particles,
                fermion_terms,
                sparse=sparse,
                atol=0.0,
            )
            self.representation = "fixed_n"
            return self.H

        terms = _qubit_terms(fermion_terms, self.L)
        hamiltonian = _sum_qubit_terms(terms, self.L, simplify)
        self.H = hamiltonian.to_matrix() if matrix else hamiltonian
        self.basis = None
        self.representation = "full"
        return self.H
