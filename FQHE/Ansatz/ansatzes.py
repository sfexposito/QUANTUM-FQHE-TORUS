# Copyright1: Tecnalia: Research & Innovation 2025
# Author: Raúl Ignacio Guerrero Avilés
# If you edit this file. Please add your affiliation and author too.
from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from .ansatz_utils import A_gate, find_consecutive, find_empty_qubits, fill_segments, rename_parameters


def Gard_ansatz3(init_circuit: QuantumCircuit, blocks:int=1, barriers:bool=False, time_reversal:bool=False, invert_layers: bool = False)-> QuantumCircuit:
    """Append nearest-neighbor particle-number-preserving blocks to a prepared circuit.

    Parameters
    ----------
    init_circuit : QuantumCircuit
        Circuit with X gates marking occupied orbitals.
    blocks : int
        Number of blocks, including the root-dependent first block.
    barriers : bool
        Append a barrier after each block when true.
    time_reversal : bool
        Fix the phase to zero when true. Otherwise vary the phase and mixing angle.
    invert_layers : bool
        Swap the even and odd sublayers of subsequent blocks when true.

    Returns
    -------
    QuantumCircuit
        Parameterized circuit. Assign positional angle vectors in the order of circuit.parameters."""

    c_block = QuantumCircuit(init_circuit.num_qubits)
    xblocks_segments = [ (vv,vv+len(k)-1)  for k,v in find_consecutive(circuit=init_circuit, instruction_str='x').items() for vv in v if len(v)!=0 ]
    empty_segments   = [ (vv,vv+len(k)-1)  for k,v in find_empty_qubits(circuit=init_circuit, instruction_str='x').items() for vv in v if len(v)!=0]
    fill_segments(circuit = c_block, segments = xblocks_segments, time_reversal=time_reversal)
    fill_segments(circuit = c_block, segments = empty_segments, time_reversal=time_reversal)
    renames = {old:Parameter(v) for k, v in rename_parameters(c_block).items() for old in c_block.parameters if old.name == k}
    num_qubits = init_circuit.num_qubits

    for n in range(blocks):
        # print(n)
        if n ==0:
            final_circuit = init_circuit.compose(c_block)
            c_block.assign_parameters(renames,inplace=True)
            lastblock_numparameters = final_circuit.num_parameters

        else:
            if num_qubits %2 ==0:
                even = list(range(0,num_qubits,2))
                odd  = list(range(1,num_qubits-1,2))
                
            else:
                even = list(range(0,num_qubits-1,2))
                odd  = list(range(1,num_qubits-1,2))

            if invert_layers:
                even, odd = odd, even

            # [print(r'$\theta_{%d}$' % int(lastblock_numparameters + i+1), pindex+1)   for pindex, i in zip(range(len(even)),even)]
            if time_reversal == True:
                [final_circuit.append(A_gate(params=[0,Parameter(r'$\theta_{%d}$' % int(lastblock_numparameters + pindex+1))]),[i,i+1]) for pindex, i in zip(range(len(even)),even)]
                lastblock_numparameters = final_circuit.num_parameters
                [final_circuit.append(A_gate(params=[0,Parameter(r'$\theta_{%d}$' % int(lastblock_numparameters + pindex+1))]),[i,i+1]) for pindex, i in zip(range(len(odd)),odd)]
                lastblock_numparameters = final_circuit.num_parameters
            else:
                [final_circuit.append(A_gate(params=[Parameter(r'$\phi_{%d}$' % int(lastblock_numparameters + pindex+1)),Parameter(r'$\theta_{%d}$' % int(lastblock_numparameters + pindex+1))]),[i,i+1]) for pindex, i in zip(range(len(even)),even)]
                lastblock_numparameters = final_circuit.num_parameters
                [final_circuit.append(A_gate(params=[Parameter(r'$\phi_{%d}$' % int(lastblock_numparameters + pindex+1)),Parameter(r'$\theta_{%d}$' % int(lastblock_numparameters + pindex+1))]),[i,i+1]) for pindex, i in zip(range(len(odd)),odd)]
                lastblock_numparameters = final_circuit.num_parameters                

            # [final_circuit.append(A_gate(),[i,i+1]) for i in odd]
            # final_circuit.compose(c_block,inplace=True)
            # renames = {old:Parameter(v) for k, v in rename_parameters(c_block).items() for old in c_block.parameters if old.name == k}
            # c_block.assign_parameters(renames,inplace=True)

        if barriers:
            final_circuit.barrier()
    return final_circuit


def fqhe_gard(N: int = 9, occ: int = 2, blocks: int = 1, barriers: bool = True, time_reversal: bool = False, invert_layers: bool = False)-> QuantumCircuit:
    """Build the GARD circuit with evenly spaced occupied orbitals.

    Parameters
    ----------
    N : int
        Orbital count. Qubit zero represents the lowest orbital index.
    occ : int
        Number of occupied sites placed at integer-truncated linspace indices.
    blocks : int
        Number of blocks, including the root-dependent first block.
    barriers : bool
        Append a barrier after each block when true.
    time_reversal : bool
        Fix the phase to zero when true. Otherwise vary the phase and mixing angle.
    invert_layers : bool
        Swap the even and odd sublayers of subsequent blocks when true.

    Returns
    -------
    QuantumCircuit
        Parameterized circuit. Assign positional angle vectors in the order of circuit.parameters.

    Examples
    --------
    >>> fqhe_gard(N=6, occ=2, blocks=4, time_reversal=True).num_parameters
    20"""

    init_circuit  = QuantumCircuit(N)
    whe = [int(i)for i in np.linspace(0,N-1,num=occ,endpoint=True)]
    # distances = [(i,j,j-i) for i in whe for j in whe if j>i]
    for i in whe:
        init_circuit.x(i)
    circuit = Gard_ansatz3(init_circuit=init_circuit, blocks=blocks,barriers=barriers,time_reversal=time_reversal, invert_layers=invert_layers)
    return circuit


def fqhe_gard_torus(N: int = 9, blocks: int = 1, barriers: bool = True, time_reversal: bool = False,
                     invert_layers: bool = False, init_q: int = 0)-> QuantumCircuit:
    """Build the root-initialized GARD circuit on a periodic torus.

    Parameters
    ----------
    N : int
        Orbital count. The initial occupied sites are range(init_q, N, 3).
    blocks : int
        Number of blocks, including the root-dependent first block.
    barriers : bool
        Append a barrier after each block when true.
    time_reversal : bool
        Fix the phase to zero when true. Otherwise vary the phase and mixing angle.
    invert_layers : bool
        Swap the even and odd sublayers of subsequent blocks when true.
    init_q : int
        Root offset. The Laughlin roots use 0, 1 or 2 and occupy every third orbital.

    Returns
    -------
    QuantumCircuit
        Parameterized circuit. Assign positional angle vectors in the order of circuit.parameters."""

    init_circuit  = QuantumCircuit(N)
    # whe = [int(i)for i in np.linspace(1,N-1,num=occ,endpoint=False)]
    # distances = [(i,j,j-i) for i in whe for j in whe if j>i]
    K_y = 0
    for i in range(init_q,N,3):
        init_circuit.x(i)
        K_y += i
    K_y = K_y % N
    print(f'K_y = {K_y}')
    circuit = Gard_ansatz3(init_circuit=init_circuit, blocks=blocks,barriers=barriers,time_reversal=time_reversal, invert_layers=invert_layers)
    return circuit


def fqhe_gard_torus_scalable(
    N: int = 6,
    blocks: int = 1,
    barriers: bool = True,
    time_reversal: bool = False,
    invert_layers: bool = False,
    init_q: int = 1,
) -> QuantumCircuit:

    """Tile root-dependent six-site patterns and join adjacent cells.

    Parameters
    ----------
    N : int
        Positive multiple of six orbitals.
    blocks : int
        Number of blocks, including the root-dependent first block.
    barriers : bool
        Append a barrier after each block when true.
    time_reversal : bool
        Fix the phase to zero when true. Otherwise vary the phase and mixing angle.
    invert_layers : bool
        Swap the even and odd sublayers of subsequent blocks when true.
    init_q : int
        Root offset. The Laughlin roots use 0, 1 or 2 and occupy every third orbital.

    Returns
    -------
    QuantumCircuit
        Parameterized circuit. Assign positional angle vectors in the order of circuit.parameters.

    Raises
    ------
    ValueError
        If N is not divisible by six."""
    if N % 6 != 0:
        raise ValueError("N must be multiple of 6.")

    qc = QuantumCircuit(N)

    # Laughlin root
    for q in range(init_q, N, 3):
        qc.x(q)

    patterns = {
        0: [0, 2, 1, 3, 4],   # 100
        1: [1, 3, 2, 0, 4],   # 010
        2: [2, 4, 3, 1, 0],   # 001
    }

    def add_A(q, p):
        if time_reversal:
            params = [0, Parameter(rf'$\theta_{{{p}}}$')]
        else:
            params = [
                Parameter(rf'$\phi_{{{p}}}$'),
                Parameter(rf'$\theta_{{{p}}}$')
            ]

        qc.append(A_gate(params=params), [q, q + 1])

    ncells = N // 6
    nlocal = 5 * ncells
    nbridges = ncells - 1

    # =================================================
    # FIRST BLOCK
    # =================================================

    pattern = patterns[init_q]

    if init_q in (0, 2):

        # First sublayer across all cells
        for c in range(ncells):
            offset = 6*c
            add_A(offset + pattern[0], 5*c)
            add_A(offset + pattern[1], 5*c + 1)

        # Boundary gates can share depth with the second sublayer
        for c in range(nbridges):
            add_A(6*c + 5, nlocal + c)

        # Second sublayer
        for c in range(ncells):
            offset = 6*c
            add_A(offset + pattern[2], 5*c + 2)
            add_A(offset + pattern[3], 5*c + 3)

        # Third sublayer
        for c in range(ncells):
            add_A(6*c + pattern[4], 5*c + 4)

    else:
        # q=1 root pattern
        for c in range(ncells):
            offset = 6*c

            for i, edge in enumerate(pattern):
                add_A(offset + edge, 5*c + i)

        for c in range(nbridges):
            add_A(6*c + 5, nlocal + c)

    if barriers:
        qc.barrier()

    # =================================================
    # FOLLOWING BLOCKS -> 
    # =================================================

    p = nlocal + nbridges

    for _ in range(1, blocks):

        even = list(range(0, N - 1, 2))
        odd  = list(range(1, N - 1, 2))

        if invert_layers:
            even, odd = odd, even

        for q in even:
            add_A(q, p)
            p += 1

        for q in odd:
            add_A(q, p)
            p += 1

        if barriers:
            qc.barrier()

    return qc


def warm_start_6_to_big(
    qc6_opt: QuantumCircuit,
    qc_big: QuantumCircuit,
    cell_size: int=6,
    extra_blocks: int=0,
) -> QuantumCircuit:
    
    """Bind matching local A gates of a larger circuit to a prepared cell.

    Parameters
    ----------
    qc6_opt : QuantumCircuit
        Bound cell, split into blocks by barriers.
    qc_big : QuantumCircuit
        Scalable circuit with corresponding local gates.
    cell_size : int
        Number of orbitals in each cell.
    extra_blocks : int
        Number of additional phase-fixed even/odd blocks to append.

    Returns
    -------
    QuantumCircuit
        Circuit with inherited local angles bound and the boundary angles free."""
    def get_blocks(qc):
        blocks = [[]]

        for inst in qc.data:

            if inst.operation.name == "barrier":
                if blocks[-1]:
                    blocks.append([])
                continue

            if inst.operation.label == "A" or inst.operation.name == "A":

                pair = tuple(
                    qc.find_bit(q).index
                    for q in inst.qubits
                )

                blocks[-1].append(
                    (pair, list(inst.operation.params))
                )

        return [b for b in blocks if b]

    # =================================================
    # WARM START
    # =================================================

    small_blocks = get_blocks(qc6_opt)
    big_blocks   = get_blocks(qc_big)

    n_cells = qc_big.num_qubits // cell_size

    assignments = {}
    used = set()

    for b, small_block in enumerate(small_blocks):

        big_dict = dict(big_blocks[b])

        for pair6, values in small_block:

            for c in range(n_cells):

                pair_big = tuple(
                    q + c * cell_size
                    for q in pair6
                )

                params_big = big_dict[pair_big]

                assignments.update(
                    zip(params_big, values)
                )

                used.add((b, pair_big))

    # Parameters on cell boundaries
    bridges = [
        p
        for b, block in enumerate(big_blocks)
        for pair, params in block
        if (b, pair) not in used
        for p in params
    ]

    # Bind the inherited angles
    qc = qc_big.assign_parameters(
        assignments,
        inplace=False
    )

    # =================================================
    # EXTRA MIXING BLOCKS
    # =================================================

    # Continue numbering after the existing A gates
    p = sum(
        inst.operation.label == "A" or inst.operation.name == "A"
        for inst in qc_big.data
    )

    for _ in range(extra_blocks):

        even = range(0, qc.num_qubits - 1, 2)
        odd  = range(1, qc.num_qubits - 1, 2)

        for q in list(even) + list(odd):

            theta = Parameter(rf'$\theta_{{{p}}}$')

            qc.append(
                A_gate(params=[0, theta]),
                [q, q + 1]
            )

            p += 1

        qc.barrier()

    return qc
