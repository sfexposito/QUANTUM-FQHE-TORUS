"""Nearest-neighbor gates and parameter naming for the GARD circuit builders."""
import re
from collections.abc import Sequence
from itertools import product, zip_longest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction, Gate, Parameter, ParameterExpression, ParameterVector


def find_consecutive(circuit: QuantumCircuit, instruction_str: str='x') -> dict[str, list[int]]:
    """Group consecutive occupied runs of length two or more by their instruction pattern."""
    wxlayer = _where_instruction(circuit, instruction_str=instruction_str)
    # print(wxlayer)
    wxlayer_idx = np.where(wxlayer)[0]
    case = ''.join(['T' if i==True else 'F' for i in wxlayer])
    matches = {}
    for i in range(2,len(wxlayer_idx)+1)[::-1]:
        tmp = 'T'*i
        patron = rf"(?<!T){tmp}(?!T)"
        coincidencias = re.finditer(patron, case)
        matches[tmp.replace('T',instruction_str)] = []
        for match in coincidencias:
            matches[tmp.replace('T',instruction_str)] += [match.start()]
    return matches


def find_empty_qubits(circuit: QuantumCircuit, instruction_str: str='x') -> dict[str, list[int]]:
    """Return start indices for empty runs grouped by run length."""
    wxlayer = _where_instruction(circuit, instruction_str=instruction_str)
    wxlayer_idx = np.where(wxlayer)[0]
    case    = ''.join(['T' if i==True else 'F' for i in wxlayer])
    matches = {}
    for i in range(1,circuit.num_qubits)[::-1]:
        tmp = 'F'*i

        patron = rf"(?<!F){tmp}(?!F)"
        coincidencias = re.finditer(patron, case)
        matches[tmp]=[]
        for match in coincidencias:
            matches[tmp] += [match.start()]

    return matches


def get_instruction_qubit(instruction: CircuitInstruction) -> tuple[str, list[int]]:
    """Return the instruction name and ordered qubit indices."""
    name = instruction.operation.name
    inst_qubits = [int(str(i).replace('>','').split('=')[-1]) for i in instruction.qubits]
    return name, inst_qubits


def _where_instruction(circuit:QuantumCircuit, instruction_str:str='x')-> list:

    indexes_xgates =  [] 
    for instruction in circuit.data:
        for q in instruction.qubits:
            if instruction.operation.name == instruction_str:
                indexes_xgates.append(circuit.qubits.index(q))
    indexes = []
    for qq in range(circuit.num_qubits):
            if qq in indexes_xgates:
                indexes.append(True)
            else:
                indexes.append(False)
    return indexes


def A_gate(params: Sequence[float | ParameterExpression] = ParameterVector(name='p',length=2)) -> Gate:
    
    """Build the two-orbital number-conserving gate.

    Parameters
    ----------
    params : sequence
        Phase and mixing angle in radians, in that order. Both accept Qiskit symbols.

    Returns
    -------
    Gate
        Labeled two-qubit gate for ordered neighboring orbitals."""
    Agate = QuantumCircuit(2)

    Agate.cx(1,0)
    
    Agate.rz(phi= params[0]+np.pi , qubit=1).inverse()

    Agate.ry(theta =  params[1] +0.5*np.pi , qubit=1).inverse()

    Agate.cx(0,1)
    Agate.ry(theta =  params[1] +0.5*np.pi , qubit=1)

    Agate.rz(phi   = params[0] + np.pi, qubit=1)

    Agate.cx(1,0)
    # display(Agate.draw('mpl'))
    return Agate.to_gate(label='A')


def record_instruction(circuit: QuantumCircuit, instruction_str: str='A') -> list[list[int]]:
    """List the ordered qubit indices of matching instructions."""
    names_index = [get_instruction_qubit(i)[1] for i in circuit.data if get_instruction_qubit(i)[0] == instruction_str ]
    return names_index


def count_parameters(circuit: QuantumCircuit) -> int:
    """Return the number of unbound circuit parameters."""
    nparam = circuit.num_parameters
    return nparam


def _A_apply_on(circuit,direction,verbose=False, time_reversal=False):
    tmp = list(range(0,circuit.num_qubits))
    for q2apply, d in direction:

        pair  = [q2apply,q2apply+1]

        if pair not in record_instruction(circuit,'A'):
            # if pair[0] >=0 and pair[1] >=0:
            if pair[0] in tmp and pair[1] in tmp :
                if verbose:
                    print(f'A-gate in: {pair}')
                if d == 1:

                    if  time_reversal==True:
                        paramindex  = count_parameters(circuit)

                        # params       = [0,Parameter(rf'$\theta_{paramindex}$')]
                        params       = [0,Parameter(r'$\theta_{%d}$' % paramindex)]
                        gate = A_gate(params=params)
                        gate.name='A'

                    else:
                        paramindex  = count_parameters(circuit)//2

                        # params = [Parameter(rf'$\phi_{paramindex}$'),Parameter(rf'$\theta_{paramindex}$')]
                        params = [Parameter(r'$\phi_{%d}$' % paramindex),Parameter(r'$\theta_{%d}$' % paramindex)]

                        gate = A_gate(params=params)
                    
                        gate.name='A'
                    
                    circuit.append(gate,pair)
                    
                elif d == -1:
                    paramindex  = count_parameters(circuit)
                    if  time_reversal:
                        params       = [0,Parameter(rf'$\theta_{paramindex}$')]
                    else:
                        params       = [Parameter(rf'$\phi_{paramindex}$'),Parameter(rf'$\theta_{paramindex}$')]

                    gate = A_gate(params=params)
                    gate.name ='A'
                    circuit.append(gate,pair)
    return circuit


def fill_segments(circuit:QuantumCircuit, segments:list[tuple], time_reversal:bool= False)->QuantumCircuit:
    """Append first-block A gates for the supplied inclusive orbital segments."""
    in_qubitbody        = []
    in_qubittopedge     = []
    in_qubitbottompedge = []

    for a,b in segments:

        seg = list(range(a,b+1))
    
        if 0 not in seg  and (circuit.num_qubits-1) not in seg:
            # print(seg)
            topseg = seg[:len(seg)//2+1]
            bottseg = seg[len(seg)//2:][::-1]
            for a,b in zip_longest(topseg, bottseg):
                if a != None:
                    in_qubitbody += [(a-1,1)]
                if b != None:
                    in_qubitbody += [(b,1)]

        if 0 in seg:
            in_qubittopedge += [(q,1) for q in seg[::-1]]

        if (circuit.num_qubits-1) in seg:

            in_qubitbottompedge += [(q-1,1) for q in seg]

    _A_apply_on(circuit=circuit, direction=in_qubitbody, time_reversal=time_reversal)
    _A_apply_on(circuit=circuit, direction=in_qubittopedge, time_reversal=time_reversal)
    _A_apply_on(circuit=circuit, direction=in_qubitbottompedge, time_reversal=time_reversal)
    return circuit


def params_names_and_indexes(params: Sequence[Parameter])-> tuple[list[str], list[int]]:
    """Extract distinct base names and numeric subscripts from GARD parameter labels."""

    nameslist = []
    index_list = []
    for pp in params:
        nameslist  += [pp.name.split('_')[0][2:]]
        index_list += [int(pp.name.split('_')[1].replace('}$','').replace('{',''))]
    nameslist = list(set(nameslist))
    index_list = list(set(sorted(index_list)))
    # print(nameslist,index_list)
    return nameslist, index_list


def rename_parameters(circuit: QuantumCircuit) -> dict[str, str]:
    """Return the mapping from first-block names to their shifted GARD labels."""

    old_params = circuit.parameters
    names, indexes =params_names_and_indexes(old_params)
    renames = {}
    for a,b in product(names,indexes):
        new_index = b + len(indexes)
        old_name = rf'$\{a}_{{%d}}$' % (b)
        new_name = rf'$\{a}_{{%d}}$' % (new_index)
        renames[old_name] = new_name
    return renames
