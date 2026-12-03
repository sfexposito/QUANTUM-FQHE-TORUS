# Copyright: Tecnalia: Research & Innovation 2025
# Author: Raúl Ignacio Guerrero Avilés
# If you edit this file. Please add your affiliation and author too.
from qiskit.quantum_info import SparsePauliOp
import numpy as np
def bit_op_str(i:int=0, input_str:str='I',op:str ='X') -> str:
    """Return the Pauli label after replacing character i by op."""
    input_str    = [ss for ss in input_str]

    input_str[i] = op

    return ''.join(input_str)


def sparse2list (op : SparsePauliOp=SparsePauliOp(['I'],coeffs=[1+1j])) -> tuple[list[str], list[complex]]:
    """Return lists of Pauli labels and complex coefficients in operator order."""
    str_list, coeff_list = [], []

    for oo in op.to_list():

        str_list.append(oo[0])
        coeff_list.append(oo[1])
    return str_list, coeff_list


class Second_q_operators:
    """Build Jordan–Wigner operators with orbital j mapped to qubit j.

    Parameters
    ----------
    n : int
        Number of orbitals and qubits. Qiskit Pauli labels put qubit zero at the right."""
    def __init__(self,n: int) -> None:

        self.num_qubits = n
        self.dimension  = 2**n
        
    def r_str(self,input_str:str='I',set: set[int]=set([0]),op: str='I') -> str:
        """Replace the specified character positions in a Pauli label."""
        if set:
            for n, ii in enumerate(set):
                if n ==0:
                    newstr = bit_op_str(i=ii,input_str=input_str,op=op)
                else:
                    newstr = bit_op_str(i=ii,input_str=newstr,op=op)
        else:
            newstr = input_str
        return newstr

    def creation(self,i:int=0,qiskit:bool=True) -> SparsePauliOp | tuple[list[str], list[complex]]:
        """Construct the creation operator.

        Parameters
        ----------
        i : int
            Zero-based orbital index.
        qiskit : bool
            Select the SparsePauliOp representation or the legacy label/coefficient tuple.

        Returns
        -------
        SparsePauliOp or tuple
            Fermionic operator in the selected representation."""

        tmp = 'I'*self.num_qubits
        #Term A
        A = bit_op_str(i=i,input_str=tmp, op='X')
        A = self.r_str(input_str=A,set= set(range(i)), op='Z')
        #Term B
        B = bit_op_str(i=i,input_str=tmp, op='Y')
        B = self.r_str(input_str=B,set= set(range(i)), op='Z')

        if qiskit==True:

            return SparsePauliOp([A[::-1], B[::-1]],coeffs=[0.5,-1j*0.5])
        else:
            return [A[::-1], B[::-1]],[0.5,1j*0.5]
        
    def annihilation(self,i:int=0,qiskit:bool=True) -> SparsePauliOp | tuple[list[str], list[complex]]:
        """Construct the annihilation operator.

        Parameters
        ----------
        i : int
            Zero-based orbital index.
        qiskit : bool
            Select the SparsePauliOp representation or the legacy label/coefficient tuple.

        Returns
        -------
        SparsePauliOp or tuple
            Fermionic operator in the selected representation."""

        tmp = 'I'*self.num_qubits
        #Term A
        A = bit_op_str(i=i,input_str=tmp, op='X')
        A = self.r_str(input_str=A,set= set(range(i)), op='Z')
        #Term B
        B = bit_op_str(i=i,input_str=tmp, op='Y')
        B = self.r_str(input_str=B,set= set(range(i)), op='Z')
        if qiskit==True:
            return self.creation(i=i).adjoint()
            # return SparsePauliOp([A[::-1], B[::-1]],coeffs=[0.5,1j*0.5])
        else:
            return [A[::-1], B[::-1]],[0.5,1j*0.5]
        
    def number_operator(self, i:int=0, qiskit: bool=True) -> SparsePauliOp | tuple[list[str], list[complex]]:
        """Construct the orbital occupation operator.

        Parameters
        ----------
        i : int
            Zero-based orbital index.
        qiskit : bool
            Select the SparsePauliOp representation or the legacy label/coefficient tuple.

        Returns
        -------
        SparsePauliOp or tuple
            Fermionic operator in the selected representation."""

        if qiskit==True:
            return self.transition_operator(i=i,j=i,qiskit=qiskit)
        else:
            op = self.transition_operator(i=i,j=i,qiskit=True) 
            return     sparse2list(op)
        
    def transition_operator(self, i:int=0, j:int=0, qiskit:bool=True) -> SparsePauliOp | tuple[list[str], list[complex]]:
        """Construct the transition operator c†_i c_j.

        Parameters
        ----------
        i : int
            Zero-based orbital index.
        j : int
            Orbital from which to annihilate a particle.
        qiskit : bool
            Select the SparsePauliOp representation or the legacy label/coefficient tuple.

        Returns
        -------
        SparsePauliOp or tuple
            Fermionic operator in the selected representation."""
        if qiskit==True:
             return self.creation(i=i, qiskit=qiskit).dot( self.annihilation(i=j,qiskit=qiskit)).simplify()     
        
        else:
            op = self.creation(i=i, qiskit=True).dot( self.annihilation(i=j,qiskit=True)).simplify()
            

            return  sparse2list(op)
