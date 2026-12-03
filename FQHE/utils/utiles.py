"""Statevector operations used by the legacy eigenspace expansion."""
from qiskit.quantum_info import Statevector, SparsePauliOp
import numpy as np


def operate(op: SparsePauliOp | np.ndarray, state: Statevector | np.ndarray) -> Statevector:
    """Apply the operator to a state in full qubit order."""
    newstate = np.dot(op,state)
    return Statevector(newstate) 


def expected_val(op: SparsePauliOp | np.ndarray, state: np.ndarray) -> complex:
    """Return the expectation value in the supplied full-space state."""
    return np.dot(state.conjugate(), operate(op=op,state=state))
