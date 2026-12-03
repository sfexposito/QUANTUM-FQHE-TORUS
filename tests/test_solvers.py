"""Run the normal public solver entry points with local primitives."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_optimization.utils import algorithm_globals

from FQHE import VQD, VQE
from FQHE.Ansatz.ansatz_utils import A_gate


def model():
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.append(A_gate([0, Parameter("theta")]), [0,1])
    return qc, SparsePauliOp.from_list([("IZ", 0.5), ("ZI", -0.5)])


def test_energy_overlap_and_deflation():
    qc, h = model()
    ground, _ = VQE(qc,h,StatevectorEstimator()).run([0.3], method="COBYLA", maxiter=40)
    vqd = VQD(qc, h, StatevectorEstimator(), StatevectorSampler(seed=42019), k=2, betas=[4,4])
    result, traces = vqd.run(params=[[0.3],[1.1]], refine=[True,True], maxiter=40)
    phi, psi = (Statevector(qc.assign_parameters(r.x)).data for r in result)
    np.testing.assert_allclose([ground.fun, result[0].fun, result[1].fun], [-1,-1,1], atol=1e-8)
    assert abs(np.vdot(phi,psi))**2 < 1e-8
    assert len(traces) == 2 and traces[0].energy


def test_seeded_spsa_and_history():
    qc, h = model()
    def run(*, public):
        algorithm_globals.random_seed = 42019
        solver = VQD(qc, h, StatevectorEstimator(), StatevectorSampler(seed=42019))
        initial = np.array([0.4])
        calibrate = solver.calibrate_spsa if public else solver._calibrate_spsa
        schedule = calibrate(3, initial)
        result, history = solver.run(params=[initial], method="SPSA", maxiter=3,
                                     refine=[True], spsa_settings=schedule)
        assert len(history[0].x) == len(history[0].fun) == 3
        return np.concatenate([schedule["learning_rate"], schedule["perturbation"], history[0].fun, result[0].x])
    np.testing.assert_allclose(run(public=True), run(public=False), rtol=0, atol=1e-12)
