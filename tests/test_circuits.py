"""Check binding order, locality and the two boundary-gate conventions."""
import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from FQHE import fqhe_gard, fqhe_gard_torus
from FQHE.Ansatz.ansatz_utils import A_gate
from FQHE.Ansatz.warm_starts_ import build_seeded_l6, build_seeded_l12, componer_warm_starts, vector_inicial


@pytest.mark.parametrize("N,occ,blocks,first", [
    (6,2,4,[0,4,1,3,2]),
    (7,3,6,[0,2,1,3,5,4]),
])
def test_original_layout_and_order(N, occ, blocks, first):
    qc = fqhe_gard(N, occ, blocks, time_reversal=True)
    gates = [i for i in qc.data if i.operation.label == "A"]
    regular = list(range(0, N-1, 2)) + list(range(1, N-1, 2))
    edges = [qc.find_bit(inst.qubits[0]).index for inst in gates]
    assert edges == first + regular*(blocks-1)
    assert all(qc.find_bit(inst.qubits[1]).index == edge+1 for inst,edge in zip(gates,edges))
    indices = list(range(N-1)) + list(range(N, (N-1)*blocks+1))
    names = [r"$\theta_{%d}$" % i for i in indices]
    assert [inst.operation.params[0].name for inst in gates] == names
    assert [p.name for p in qc.parameters] == sorted(names)


@pytest.mark.parametrize("q,first", [(0,[0,2,1,3,4]), (1,[1,3,2,0,4]), (2,[2,4,3,1,0])])
def test_ri_roots(q, first):
    qc = fqhe_gard_torus(6, blocks=3, init_q=q, time_reversal=True)
    assert qc.num_parameters == 15
    assert [qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name=="x"] == [q,q+3]
    assert [qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.label=="A"][:5] == first


def test_bridge_matrix_in_orbital_order():
    theta = 0.37
    order = [0,2,1,3]
    a = Operator(A_gate([0,theta])).data[np.ix_(order,order)]
    a0 = Operator(A_gate([0,0])).data[np.ix_(order,order)]
    expected = np.eye(4)
    expected[1:3,1:3] = [[np.cos(theta), -np.sin(theta)],[np.sin(theta), np.cos(theta)]]
    np.testing.assert_allclose(a0, np.diag([1,1,-1,1]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(a@a0, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a0@a0, np.eye(4), rtol=0, atol=1e-12)


def test_warm_composition_and_local_parameters():
    angles = np.linspace(0.13, 1.07, 15)
    free, seed = build_seeded_l6(angles, free_local=True, return_initial=True)
    root = Statevector(free.assign_parameters(seed))
    expected = np.kron(root.data, root.data)
    for variant in ["ordinary","identity"]:
        qc, inherited = componer_warm_starts([(free,seed)]*2, variant)
        assert qc.num_parameters == 33
        vector = vector_inicial(qc,inherited)
        new_state = Statevector(qc.assign_parameters(vector))
        fidelity = abs(np.vdot(new_state.data, expected))**2
        if variant == "identity":
            np.testing.assert_allclose(fidelity, 1, rtol=0, atol=1e-12)
        else:
            assert fidelity < 0.99
    with pytest.raises(ValueError):
        vector_inicial(free, {})
    with pytest.raises(ValueError):
        build_seeded_l12(angles)
