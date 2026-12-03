"""Small fixed-sector and observable comparisons with the published conventions."""
import numpy as np
import pytest

from FQHE import Haldane, Haldane_torus, K_penalty, T_operator
from FQHE.Jordan_Wigner_map.angular_momentum import double_particle_angular_momentum
from FQHE.utils.mathematics import FixedParticleBasis, Ky_from_state, fermionic_cyclic_shift_matrix


def square_torus():
    kappa = np.sqrt(2 * np.pi / 6)
    return Haldane_torus(6, 2 * (8 / np.pi)**0.25 * kappa**1.5, kappa)


@pytest.mark.parametrize("model,particles,degeneracy,gap", [
    (Haldane(3, 5, 1.0), 3, 1, 11/7),
    (square_torus(), 2, 3, 0.7030318),
])
def test_jordan_wigner_fixed_sector(model, particles, degeneracy, gap):
    fixed = model.build(representation="fixed_n", n_particles=particles).toarray()
    masks = list(model.basis.states)
    full = model.build(matrix=False).to_matrix()
    np.testing.assert_allclose(full[np.ix_(masks,masks)], fixed, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fixed, fixed.conj().T, rtol=0, atol=1e-12)
    values = np.linalg.eigvalsh(fixed)
    assert np.count_nonzero(abs(values) < 1e-10) == degeneracy
    assert values[degeneracy] == pytest.approx(gap, abs=5e-7, rel=0)


def test_basis_and_translation():
    assert FixedParticleBasis(4, 2).states == (12, 10, 9, 6, 5, 3)
    ty = T_operator(6)
    penalty = K_penalty(ty, 5, 6)
    root = np.eye(64)[:, 18]  # occupations 1 and 4
    np.testing.assert_allclose(penalty.to_matrix() @ root, 0, atol=1e-12)
    np.testing.assert_allclose(Ky_from_state(root, 2, 6).K_weights(), [0,0,0,0,0,1])
    shift = fermionic_cyclic_shift_matrix(6)
    assert shift[3,33] == -1  # 0,5 -> 1,0 requires one interchange
    np.testing.assert_array_equal(np.linalg.matrix_power(shift, 6), np.eye(64))


def test_sphere_angular_momentum_projectors():
    model = Haldane(3, 5, 1.0)
    fixed = model.build(representation="fixed_n", n_particles=3, sparse=False)
    masks = list(model.basis.states)
    eig, vectors = np.linalg.eigh(fixed)
    op = double_particle_angular_momentum(l=3, N=7).L2().simplify()
    assert len(op) == 98
    l2 = op.to_matrix()[np.ix_(masks,masks)]
    for energy, angular in [(0,0), (11/7,12)]:
        subspace = vectors[:, abs(eig-energy) < 1e-10]
        np.testing.assert_allclose(l2 @ subspace, angular*subspace, rtol=0, atol=1e-12)
