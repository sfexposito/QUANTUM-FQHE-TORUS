"""Three-block warm-start circuits with caller-supplied angles, in radians."""
from collections.abc import Mapping, Sequence
import re
from typing import Literal, TypeAlias

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter

SeedMap: TypeAlias = dict[Parameter, float]
SeededCircuit: TypeAlias = tuple[QuantumCircuit, SeedMap]

_ANGLE = Parameter("_angle")
_A = QuantumCircuit(2, name="A")
_A.cx(1, 0)
_A.rz(-np.pi, 1)
_A.ry(-(_ANGLE + np.pi / 2), 1)
_A.cx(0, 1)
_A.ry(_ANGLE + np.pi / 2, 1)
_A.rz(np.pi, 1)
_A.cx(1, 0)


def _A_gate(angle: float | Parameter) -> Gate:
    """Bind the one-angle A gate to a number or a symbol."""
    if isinstance(angle, (int, float, np.number)):
        label = f"A({float(angle):.3f})"
    else:
        label = f"A({angle})"
    return _A.assign_parameters({_ANGLE: angle}).to_gate(label=label)


_A0 = _A_gate(0.0)
_FIRST = (1, 3, 2, 0, 4)
_REGULAR = (0, 2, 4, 1, 3)


def build_seeded_l6(parameters: Sequence[float], *, free_local: bool = False, return_initial: bool = False) -> QuantumCircuit | SeededCircuit:
    """Construct the three-block q=1 seed on six orbitals.

    Parameters
    ----------
    parameters : sequence of float
        Fifteen angles in the lexicographic Qiskit order of the single-cell GARD circuit.
    free_local : bool
        Replace local angles by independent parameters.
    return_initial : bool
        Return the parameter-to-value map alongside the circuit.

    Returns
    -------
    QuantumCircuit or tuple
        Cell, optionally paired with its initial values.

    Raises
    ------
    ValueError
        If the supplied vector has a length other than 15."""
    qc = QuantumCircuit(6, name="warm_L6")
    qc.x(1)
    qc.x(4)
    initial = {}

    blocks_ids = (
        (0, 1, 2, 3, 4),
        (6, 7, 8, 9, 10),
        (11, 12, 13, 14, 15),
    )
    names = sorted(f"$\\theta_{{{i}}}$" for ids in blocks_ids for i in ids)
    values = dict(zip(names, parameters, strict=True))

    for block, ids in enumerate(blocks_ids):
        for i, (edge, idx) in enumerate(zip(_FIRST if block == 0 else _REGULAR, ids)):
            angle = float(values[f"$\\theta_{{{idx}}}$"])
            if free_local:
                p = Parameter(f"local_b{block}_i{i}")
                initial[p] = angle
                angle = p
            qc.append(_A_gate(angle), [edge, edge + 1])
        qc.barrier()

    return (qc, initial) if return_initial else qc


def build_seeded_l12(parameters: Sequence[float], *, free_bridges: bool = False, free_local: bool = False, return_initial: bool = False) -> QuantumCircuit | SeededCircuit:
    """Construct the two-cell q=1 layout with identity-initializable bridges.

    Parameters
    ----------
    parameters : sequence of float
        Thirty-three angles in the sorted union of the three theta labels (10, 19, 30)
        and the thirty ws_g{cell}_b{block}_i{gate} labels.
    free_bridges, free_local : bool
        Expose the corresponding angles as independent parameters.
    return_initial : bool
        Pair the circuit with the seed map for its free parameters.

    Returns
    -------
    QuantumCircuit or tuple
        Twelve-orbital circuit, optionally paired with its initial values.

    Raises
    ------
    ValueError
        If the supplied vector has a length other than 33."""
    qc = QuantumCircuit(12, name="warm_L12_GARD_identity")
    for j in (1, 4, 7, 10):
        qc.x(j)

    names = sorted(
        [f"$\\theta_{{{i}}}$" for i in (10, 19, 30)] +
        [f"ws_g{cell}_b{block}_i{i}"
         for cell in range(2) for block in range(3) for i in range(5)]
    )
    values = dict(zip(names, parameters, strict=True))
    initial = {}
    bridges = [Parameter(f"bridge5_6_{i + 1}") for i in range(3)] if free_bridges else None

    def local_gate(cell, block, i):
        angle = float(values[f"ws_g{cell}_b{block}_i{i}"])
        if free_local:
            p = Parameter(f"local_c{cell}_b{block}_i{i}")
            initial[p] = angle
            angle = p
        return _A_gate(angle)

    def bridge_gate(block):
        idx = (10, 19, 30)[block]
        angle = float(values[f"$\\theta_{{{idx}}}$"])
        if free_bridges:
            p = bridges[block]
            initial[p] = angle
            angle = p
        return _A_gate(angle)

    for block in range(3):
        if block == 0:
            # Apply all ten local gates, then the first bridge.
            for cell in range(2):
                for i, edge in enumerate(_FIRST):
                    qc.append(local_gate(cell, block, i),
                              [6 * cell + edge, 6 * cell + edge + 1])
            qc.append(_A0, [5, 6])
            qc.append(bridge_gate(block), [5, 6])
        else:
            # Apply the even sublayer then the odd sublayer, including the boundary at 5.
            edges = list(range(0, 11, 2)) + list(range(1, 11, 2))
            local_number = {edge: i for i, edge in enumerate(_REGULAR)}
            for edge in edges:
                if edge == 5:
                    qc.append(_A0, [5, 6])
                    qc.append(bridge_gate(block), [5, 6])
                else:
                    cell = edge // 6
                    i = local_number[edge % 6]
                    qc.append(local_gate(cell, block, i), [edge, edge + 1])
        qc.barrier()

    return (qc, initial) if return_initial else qc


def _tres_bloques(qc: QuantumCircuit) -> list[list]:
    """Split a component into its three barrier-delimited blocks."""
    partes = [[]]
    for inst in qc.data:
        if inst.operation.name == "barrier":
            if not partes[-1]:
                raise ValueError("A barrier must follow a nonempty block.")
            partes.append([])
        else:
            partes[-1].append(inst)

    if not partes[-1]:
        partes.pop()
    if len(partes) != 3:
        raise ValueError("Each circuit must contain three blocks separated by barriers.")
    return partes


def componer_warm_starts(
    circuitos: Sequence[QuantumCircuit | SeededCircuit],
    bridge_type: Literal["ordinary", "identity"] = "identity",
) -> SeededCircuit:
    """Join three-block components on neighboring cell boundaries.

    Parameters
    ----------
    circuitos : sequence
        Bound circuits or (circuit, seed map) pairs with one value per free parameter.
        Each has three barrier-delimited blocks and a multiple of six qubits.
    bridge_type : {"identity", "ordinary"}
        Identity appends A(0) followed by A(theta). Ordinary appends A(theta).

    Returns
    -------
    tuple
        Combined circuit and seed map. Each new boundary contributes three
        independent angles initialized to zero. Earlier bridge seeds are transferred.

    Raises
    ------
    ValueError
        If an input has an incompatible block layout, qubit count or seed map."""
    if bridge_type not in ("identity", "ordinary"):
        raise ValueError("bridge_type must be 'identity' or 'ordinary'.")
    if not circuitos:
        raise ValueError("Provide at least one circuit.")

    componentes = []
    offsets = []
    fronteras = []
    offset = 0

    for j, item in enumerate(circuitos):
        if isinstance(item, QuantumCircuit):
            qc, initial = item, {}
        else:
            qc, initial = item
            initial = dict(initial)

        if qc.num_clbits:
            raise ValueError("Components must have no classical bits.")
        if qc.num_qubits % 6:
            raise ValueError("Each component must have a multiple of six qubits.")
        if set(qc.parameters) != set(initial):
            raise ValueError(
                f"Component {j} needs initial values for "
                "every free parameter in (qc, initial)."
            )

        # Shift earlier bridge labels to global qubit indices.
        # Keep each component’s local parameters independent.
        rename = {}
        for p in qc.parameters:
            match = re.fullmatch(r"bridge(\d+)_(\d+)_(\d+)", p.name)
            if match:
                q1, q2, numero = map(int, match.groups())
                name = f"bridge{offset + q1}_{offset + q2}_{numero}"
            else:
                name = f"part{j}_{p.name}"
            if name != p.name:
                rename[p] = Parameter(name)
        copy = qc.assign_parameters(rename) if rename else qc.copy()
        seeded = {rename.get(p, p): float(v) for p, v in initial.items()}

        componentes.append((copy, _tres_bloques(copy), seeded))
        offsets.append(offset)
        if j > 0:
            fronteras.append(offset - 1)
        offset += qc.num_qubits

    qc_total = QuantumCircuit(offset)
    # Label each bridge by its qubit pair and block number.
    theta = {
        (j, block): Parameter(f"bridge{edge}_{edge + 1}_{block + 1}")
        for j, edge in enumerate(fronteras)
        for block in range(3)
    }

    initial_total = {}
    for _, _, seeded in componentes:
        initial_total.update(seeded)
    initial_total.update({p: 0.0 for p in theta.values()})

    for block in range(3):
        operaciones = []

        for (sub, partes, _), start in zip(componentes, offsets):
            for inst in partes[block]:
                q = [start + sub.find_bit(bit).index for bit in inst.qubits]
                gate = inst.operation
                # Update the gate label to reflect its new parameter.
                if gate.name == "A" and gate.params:
                    gate = gate.copy()
                    gate.label = f"A({gate.params[0]})"
                operaciones.append((q[0], gate, q))

        if block == 0:
            # Insert this bridge after the first local block.
            for _, gate, q in operaciones:
                qc_total.append(gate, q)
            for j, edge in enumerate(fronteras):
                if bridge_type == "identity":
                    qc_total.append(_A0, [edge, edge + 1])
                qc_total.append(_A_gate(theta[j, 0]), [edge, edge + 1])
        else:
            # Place later bridges within the odd sublayer.
            for j, edge in enumerate(fronteras):
                if bridge_type == "identity":
                    operaciones.append((edge, _A0, [edge, edge + 1]))
                operaciones.append((edge, _A_gate(theta[j, block]),
                                    [edge, edge + 1]))
            # Stable ordering keeps A(0) ahead of A(theta).
            operaciones.sort(key=lambda x: (x[0] % 2, x[0]))
            for _, gate, q in operaciones:
                qc_total.append(gate, q)

        qc_total.barrier()

    if set(qc_total.parameters) != set(initial_total):
        raise RuntimeError("Circuit parameters and seed keys differ.")

    return qc_total, initial_total


def vector_inicial(qc: QuantumCircuit, initial_values: Mapping[Parameter, float]) -> np.ndarray:
    """Order a seed map for positional Qiskit binding.

    Parameters
    ----------
    qc : QuantumCircuit
        Circuit whose free parameters set the order.
    initial_values : mapping
        One angle in radians for each Parameter object.

    Returns
    -------
    numpy.ndarray
        Initial vector accepted by qc.assign_parameters.

    Raises
    ------
    ValueError
        If the parameter keys differ from those of the circuit."""
    if set(qc.parameters) != set(initial_values):
        raise ValueError("Seed keys must match qc.parameters.")
    return np.array([initial_values[p] for p in qc.parameters], dtype=float)
