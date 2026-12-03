"""Transfer optimized cell parameters into a larger GARD circuit."""
from typing import Literal
from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


@dataclass
class WarmStartSpecification:
    """Circuit, parameter roles and per-Parameter seed values for tiled cells."""
    circuit: QuantumCircuit
    initial_values: dict[Parameter, float]
    warm_parameters: tuple[Parameter, ...]
    bridge_parameters: tuple[Parameter, ...]
    grouping: tuple[int, ...]
    cell_size: int
    gate_metadata: list[dict]


def make_cell_groups(n_cells: int, strategy: Literal["mirror", "independent", "all", "custom"] = 'mirror', custom: Sequence[int] | None = None) -> tuple[int, ...]:
    """Assign cell indices to independent, shared, reflection-paired or user-defined parameter groups."""
    if n_cells < 1:
        raise ValueError('n_cells must be positive')
    if strategy == 'mirror':
        labels = [min(i, n_cells-1-i) for i in range(n_cells)]
    elif strategy == 'all':
        labels = [0]*n_cells
    elif strategy == 'independent':
        labels = list(range(n_cells))
    elif strategy == 'custom':
        if custom is None or len(custom) != n_cells:
            raise ValueError('custom groups must contain one group label per cell')
        labels = list(custom)
    else:
        raise ValueError('strategy must be mirror, all, independent or custom')
    # Normalize labels to stable 0..n_groups-1 names.
    unique = dict.fromkeys(labels)
    lookup = {label: idx for idx, label in enumerate(unique)}
    return tuple(lookup[x] for x in labels)


def _a_blocks(circuit: QuantumCircuit):
    blocks, current = [], []
    for inst in circuit.data:
        if inst.operation.name == 'barrier':
            if current:
                blocks.append(current)
                current = []
            continue
        if inst.operation.name == 'A' or inst.operation.label == 'A':
            pair = tuple(circuit.find_bit(q).index for q in inst.qubits)
            if len(pair) != 2:
                raise ValueError('Warm start expects 2-qubit Gard gates')
            current.append((pair, tuple(inst.operation.params)))
    if current:
        blocks.append(current)
    return blocks


def build_parameterized_warm_start(
    small_ansatz: QuantumCircuit,
    small_optimized_params: Sequence[float],
    scalable_ansatz: QuantumCircuit,
    *,
    grouping: Literal["mirror", "independent", "all", "custom"] = 'mirror',
    custom_groups: Sequence[int] | None = None,
    bridge_initial: float = 0.0,
) -> WarmStartSpecification:
    """Transfer a small cell's optimized angles to the matching gates of a larger circuit.

    Parameters
    ----------
    small_ansatz : QuantumCircuit
        Phase-fixed root circuit, with barriers separating its blocks.
    small_optimized_params : sequence of float
        Starting angles in small_ansatz.parameters order.
    scalable_ansatz : QuantumCircuit
        Larger circuit built with matching blocks and directed local edges.
    grouping : {"mirror", "independent", "all", "custom"}
        Choose which copies share local variational parameters.
    custom_groups : sequence of int, optional
        Group label per cell when grouping is custom.
    bridge_initial : float
        Initial angle in radians on each ordinary boundary gate.

    Returns
    -------
    WarmStartSpecification
        Symbolic circuit, initial values, bridge parameters and their local assignments.

    Raises
    ------
    ValueError
        For an incompatible cell size, parameter vector, grouping or gate schedule."""
    small_size = small_ansatz.num_qubits
    L = scalable_ansatz.num_qubits
    if L % small_size:
        raise ValueError('The large system must comprise complete small cells')
    if len(small_optimized_params) != small_ansatz.num_parameters:
        raise ValueError('Small seed parameter vector has the wrong length')
    n_cells = L//small_size
    groups = make_cell_groups(n_cells, grouping, custom_groups)
    seed = small_ansatz.assign_parameters(np.asarray(small_optimized_params, dtype=float))
    small_blocks = _a_blocks(seed)
    large_blocks = _a_blocks(scalable_ansatz)
    if len(small_blocks) != len(large_blocks):
        raise ValueError('Mismatching A-gate block count between seed and scalable ansatz')

    param_substitution = {}
    parameter_by_key = {}
    initial_values = {}
    metadata = []
    for block_idx, (small_block, big_block) in enumerate(zip(small_blocks, large_blocks)):
        big_lookup = {}
        for pair, args in big_block:
            if pair in big_lookup:
                raise ValueError(f'Duplicate A gate on {pair} within block {block_idx}')
            big_lookup[pair] = args
        for local_idx, (small_pair, seed_args) in enumerate(small_block):
            # Qiskit Gate.params normally contains only the *free* θ (one
            # item); tolerate legacy gates that expose [fixed_phi=0, θ].
            if len(seed_args) not in (1, 2) or (len(seed_args) == 2 and not np.isclose(float(seed_args[0]), 0)):
                raise ValueError('Requires phase-fixed one-angle Gard seed gates')
            seed_theta = float(seed_args[-1])
            for cell in range(n_cells):
                pair = tuple(q + small_size*cell for q in small_pair)
                if pair not in big_lookup:
                    raise ValueError(f'Missing seed gate {pair} in large block {block_idx}')
                args = big_lookup[pair]
                if len(args) not in (1, 2) or (len(args) == 2 and not np.isclose(float(args[0]), 0)):
                    raise ValueError('Requires phase-fixed one-angle large Gard gates')
                old = args[-1]
                if not isinstance(old, Parameter):
                    raise ValueError(f'Expected free parameter on gate {pair}')
                key = (groups[cell], block_idx, local_idx)
                if key not in parameter_by_key:
                    new_param = Parameter(f'ws_g{groups[cell]}_b{block_idx}_i{local_idx}')
                    parameter_by_key[key] = new_param
                    initial_values[new_param] = seed_theta
                if old in param_substitution and param_substitution[old] != parameter_by_key[key]:
                    raise ValueError('A large-gate parameter was reused inconsistently')
                param_substitution[old] = parameter_by_key[key]
                metadata.append({'cell': cell, 'group': groups[cell],
                                 'block': block_idx, 'local_gate': local_idx,
                                 'qubits': pair, 'parameter': parameter_by_key[key].name})

    all_big_params = set(scalable_ansatz.parameters)
    bridges = tuple(sorted(all_big_params - set(param_substitution), key=lambda p: p.name))
    # Assignment may tie several old parameters to one new symbol.
    circuit = scalable_ansatz.assign_parameters(param_substitution, inplace=False)
    for bridge in bridges:
        initial_values[bridge] = float(bridge_initial)
    warm = tuple(parameter_by_key.values())
    if circuit.num_parameters != len(warm) + len(bridges):
        raise AssertionError('Mismatch after seed parameter sharing')
    return WarmStartSpecification(circuit, initial_values, warm, bridges,
                                  groups, small_size, metadata)
