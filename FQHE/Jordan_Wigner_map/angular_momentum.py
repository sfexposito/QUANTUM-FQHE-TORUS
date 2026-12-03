from .second_q_ops import Second_q_operators
import numpy as np
from itertools import product
from qiskit.quantum_info import Operator
import numpy as np

from qiskit.quantum_info import SparsePauliOp


class double_particle_angular_momentum:
    """Build total angular momentum squared in the sphere occupation basis.

    Parameters
    ----------
    l : float
        Single-particle angular momentum S.
    hbar : float
        Angular-momentum unit. L2 carries its square.
    N : int
        Number of qubits. Use 2S+1 for the complete shell."""
    def __init__ (self,l: float=1,hbar:float=1,N:int=6) -> None:

        self.L = l
        self.N = N
        self.hbar = hbar
        self.sq = Second_q_operators(n=N)


    def m_values(self) -> list[float]:

        """Return orbital projections in ascending order."""
        projections_lst = []
        for n in range(100):
            if n == 0:
                j = -self.L
            if j <= self.L:
                projections_lst.append(j)
                j +=1
        return projections_lst

    def m_values_dict(self) -> dict[float, int]:
        """Map each magnetic projection to its orbital index."""
        return {   m:n    for n, m in enumerate(self.m_values())}

    def double_excitation(self,a:int,b:int,c:int,d:int)->SparsePauliOp:
        """Build the ordered product c†_a c_b c†_c c_d."""
        A = self.sq .creation(i=c).dot(self.sq .annihilation(i=d))
        B = self.sq .annihilation(i=b).dot(A)
        C = self.sq .creation(i=a).dot(B)
        return C

    def lplm(self,i:int=0,j:int=1)->SparsePauliOp | float:
        """Return the contribution from raising orbital i and lowering orbital j."""
        if i== (self.N-1) or j == 0:
            op = 0
            # print('i',i)
        else:
            op = self.double_excitation(a=i+1,b=i,c=j-1,d=j)

        coeffplus = np.sqrt((self.L - self.m_values()[i])*(self.L+self.m_values()[i] + 1 ) ) 
        coeffminus = np.sqrt((self.L + self.m_values()[j])*(self.L-self.m_values()[j] + 1 ) )
        coeff = coeffplus * coeffminus * (self.hbar**2)

        # print(coeff,'lplm')

        return op * coeff


    def lmlp(self,i:int=0,j:int=1)->SparsePauliOp | float:

        """Return the contribution from lowering orbital i and raising orbital j."""
        if j==(self.N-1) or i==0:
            op = 0
            # print(j)
        else:
            op = self.double_excitation(a=i-1,b=i,c=j+1,d=j)
            
        coeffminus = np.sqrt((self.L + self.m_values()[i])*(self.L-self.m_values()[i] + 1 ) ) 
        coeffplus = np.sqrt((self.L - self.m_values()[j])*(self.L+self.m_values()[j] + 1 ) )

        coeff = coeffplus * coeffminus * (self.hbar**2)
        # print(coeff,'lmlp')
        return op *coeff
    
    def lz2(self,i:int=0,j:int=1)->SparsePauliOp:

        """Return the two-orbital contribution to angular momentum squared along z."""
        op = self.double_excitation(a=i,b=i,c=j,d=j) * self.m_values()[i] * self.m_values()[j]  * (self.hbar**2)

        return op
    def l2(self,i:int=0,j:int=1)->SparsePauliOp:
        """Combine the two ladder products and the z contribution for orbital pair (i, j)."""

        return 0.5*(self.lplm(i=i,j=j) + self.lmlp(i=i,j=j)) + self.lz2(i=i,j=j)

    def L2(self)->SparsePauliOp:
        """Return total angular momentum squared, summed over all orbital pairs."""
        sum = 0
        for i in range(len(self.m_values())):
            for j in range(len(self.m_values())):
                sum += self.l2(i=i, j=j) 
        return  sum
    