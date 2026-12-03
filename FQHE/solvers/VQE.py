# Copyright: Tecnalia: Research & Innovation 2025
# Author: Raúl Ignacio Guerrero Avilés
# If you edit this file. Please add your affiliation and author too.


from qiskit.providers import BackendV2
from collections.abc import Sequence
from numpy.typing import ArrayLike
from typing import Any
from scipy.optimize import minimize, OptimizeResult
from typing import Callable, Union, Optional
from qiskit import QuantumCircuit
from qiskit_ibm_runtime import QiskitRuntimeService, Session
from qiskit.primitives import StatevectorEstimator
from qiskit_ibm_runtime import EstimatorV2 , EstimatorOptions, OptionsV2
from qiskit.quantum_info import SparsePauliOp
import numpy as np
from qiskit.transpiler import PassManager
import os


class OptimizationStop(Exception):
    """Internal exception used to stop SciPy optimizers gracefully."""
    pass


class history:
    """Recorded parameter vectors and objective values from the optimizer callbacks."""
    def __init__(self) -> None:
        self.fun = []
        self.x = []
        # store raw OptimizeResult / intermediate callback objects when available
        self.opt_results = []
        
class VQE:
    """Ground-state variational energy minimization.

    The standalone VQE interface is deprecated and retained for historical
    scripts. Use VQD(k=1) with additional penalties disabled for the same
    energy objective in new calculations.

    Parameters
    ----------
    ansatz : QuantumCircuit
        Parameterized state preparation. Positional vectors follow ansatz.parameters.
    hamiltonian : SparsePauliOp
        Hamiltonian in the circuit's orbital order.
    estimator : StatevectorEstimator or type[EstimatorV2]
        A local estimator instance, or the Runtime primitive class for a hardware run.
    backend : BackendV2, optional
        Runtime backend for an explicitly configured hardware run.
    transpiler : PassManager, optional
        Pass manager for the selected backend.
    estimator_options : EstimatorOptions, optional
        Runtime settings for energy measurements."""
    def __init__(self, ansatz:QuantumCircuit, hamiltonian:SparsePauliOp,
                 estimator: StatevectorEstimator | type[EstimatorV2],
                 backend: BackendV2 | None=None,
                 transpiler:Optional[PassManager]=None, 
                 estimator_options:Optional[EstimatorOptions]=None) -> None:
        self._ansatz      = ansatz
        self._hamiltonian = hamiltonian

        if isinstance(estimator, StatevectorEstimator):
            self.estimator = estimator
        elif issubclass(estimator, EstimatorV2):
            self.estimator = estimator
            if backend is None:
                raise TypeError('No backend provided. Backend must be provided for EstimatorV2.')    
            self.backend     = backend
            # Transpilation
            self._ansatz      = transpiler.run(self._ansatz)
            self._hamiltonian = self._hamiltonian.apply_layout(self._ansatz.layout)
        
        # storage for intermediate optimization history
        self.history     = history()
        # internal counters used by the callback/progress reporter
        self._iter_count = 0
        self.maxiter    = None
   
        
        #Estimator options
        self.estimator_options = estimator_options

    def callback(self, intermediate_result: OptimizeResult) -> None:
        """Record the SciPy intermediate result and update the progress display."""
        # increment iteration counter
        self._iter_count += 1

        # determine x and fun depending on the callback payload
        xk = None
        fun = None
        try:
            # case: OptimizeResult-like object
            if hasattr(intermediate_result, 'fun'):
                fun = intermediate_result.fun
            if hasattr(intermediate_result, 'x'):
                xk = intermediate_result.x
        except Exception:
            pass

        # fallback: callback may receive the parameter vector directly
        if xk is None:
            try:
                xk = np.asarray(intermediate_result)
            except Exception:
                xk = None

        # if fun still unknown, evaluate cost (may call the estimator)
        if fun is None and xk is not None:
            try:
                fun = self.cost(xk)
            except Exception:
                fun = None

        # store into history
        if fun is not None:
            self.history.fun.append(fun)
        if xk is not None:
            self.history.x.append(xk)
        # store the raw intermediate object where available
        self.history.opt_results.append(intermediate_result)

        prev = self.history.fun[-2] if len(self.history.fun) > 1 else 0.0
        # print a simple progress bar
        total       = self.maxiter or 0
        if total and total > 0:
            frac    = min(1.0, float(self._iter_count) / float(total))
            bar_len = 40
            filled  = int(round(bar_len * frac))
            bar     = '#' * filled + '-' * (bar_len - filled)
            pct     = int(frac * 100)
            energy_str = f"{fun:.8f}" if fun is not None else "N/A"
            # carriage return to update the same line
            print(f"\rIter {self._iter_count}/{total} [{bar}] {pct}%  Energy: {energy_str} diff: {prev-fun}", end='', flush=True)
            if self._iter_count >= total:
                print()  # newline after completion
        else:
            # unknown total, print a short line per iteration
            energy_str = f"{fun:.8f}" if fun is not None else "N/A"
            print(f"Iter {self._iter_count} Energy: {energy_str} diff: {prev-fun}")

        # Checking for stop condition (graceful)
        if os.path.isfile("STOP"):
            # mark stop requested and remove the sentinel file
            try:
                os.remove("STOP")
            except Exception:
                pass
            self._stop_requested = True
            # raise a controlled exception which will be caught in run()
            raise OptimizationStop("STOP file found. Stopping optimization.")

    def callback_spsa(self, nfev: int, parameters: np.ndarray, value: float, stepsize: float, accepted: bool ) -> bool:
        """Record the SPSA iteration and return the callback stop flag."""
       # Checking for stop condition (graceful)
        if os.path.isfile("STOP"):
            try:
                os.remove("STOP")
            except Exception:
                pass
            self._stop_requested = True
            # For Qiskit's SPSA termination checker: return True to stop optimization
            print("\nSTOP file found. Requesting SPSA termination.")
            return True


        # increment iteration counter (niter may be provided by SPSA)
        if accepted:
            self._iter_count += 1
        else:
            return False

        # normalize xk and fx
        xk = None
        try:
            xk = np.asarray(parameters)
        except Exception:
            xk = None

        
        fun = value
        try:
            fun = float(value)
        except Exception:
            fun = None

        # store into history
        if fun is not None:
            self.history.fun.append(fun)
        if xk is not None:
            self.history.x.append(xk)
        # keep raw callback args for debugging
        self.history.opt_results.append({'xk': xk, 'fx': fun, 'nfev': nfev})

        # print a small progress indication
        prev = self.history.fun[-2] if len(self.history.fun) > 1 else 0.0
        total = self.maxiter or 0
        if total and total > 0:
            frac = min(1.0, float(self._iter_count) / float(total))
            bar_len = 40
            filled = int(round(bar_len * frac))
            bar = '#' * filled + '-' * (bar_len - filled)
            pct = int(frac * 100)
            energy_str = f"{fun:.8f}" if fun is not None else "N/A"
            print(f"\rSPSA Iter {self._iter_count}/{total} [{bar}] {pct}% Energy: {energy_str} diff: {prev-fun}", end='', flush=True)
            if self._iter_count >= total:
                print()
        else:
            energy_str = f"{fun:.8f}" if fun is not None else "N/A"
            print(f"SPSA Iter {self._iter_count} Energy: {energy_str} diff: {prev-fun}")
 
        return False

    def cost(self, parameters: ArrayLike) -> float:

        # pub    = (self.ansatz, [self.hamiltonian], [parameters])
        """Evaluate the variational energy at angles supplied in circuit.parameters order."""
        pub    = (self._ansatz, [self._hamiltonian], [parameters])
        result = self.estimator.run(pubs=[pub]).result()
        energy = result[0].data.evs[0]
        return energy
    
    def run(self, init_params: ArrayLike, method: str='cobyla', maxiter: int=200, tol: float=1e-9, bounds: Sequence[tuple[float | None, float | None]] | None=None, 
            minimizer_options: dict[str, Any] | None=None, calibrate_spsa:bool=False) -> tuple[OptimizeResult, history]:
        
        """Minimize the expectation value of the Hamiltonian.

        Parameters
        ----------
        init_params : array_like
            Starting angles in circuit.parameters order.
        method : str
            SciPy minimizer name locally, or SPSA on Runtime.
        maxiter : int
            Optimizer iteration budget.
        tol : float
            Tolerance passed to the SciPy minimizer.
        bounds : sequence, optional
            Lower and upper bounds in radians.
        minimizer_options : dict, optional
            Options forwarded to the selected optimizer.
        calibrate_spsa : bool
            Calibrate the Runtime SPSA schedules before minimization.

        Returns
        -------
        tuple
            SciPy or Qiskit result with x and fun, and the callback history."""
        print(f'Running VQE with method {method} ...')

        if minimizer_options is None:  
            minimizer_options = {'maxiter': maxiter, 'disp': True}
        
        if 'maxiter' not in minimizer_options:
            minimizer_options['maxiter'] = maxiter
         
        # let the callback know the expected maximum iterations
        self.maxiter = maxiter
        if isinstance(self.estimator, StatevectorEstimator):
            # Non-EstimatorV2 case
            try:
                result = minimize(fun     = self.cost,
                                x0      = init_params,
                                method  = method,
                                tol     = tol,
                                bounds  = bounds,
                                options = minimizer_options,
                                callback = self.callback)
            
            except OptimizationStop:
                # build a sensible OptimizeResult from history
                res = OptimizeResult()
                if len(self.history.fun) > 0:
                    best_idx = int(np.argmin(self.history.fun))
                    res.x = np.asarray(self.history.x[best_idx])
                    res.fun = float(self.history.fun[best_idx])
                    res.message = 'Optimization stopped by user; returned best history entry.'
                else:
                    res.x = init_params
                    res.fun = None
                    res.message = 'Optimization stopped by user; no history available.'
                return res, self.history
            
        elif issubclass(self.estimator, EstimatorV2):
            with Session(backend=self.backend) as session:
                self.estimator = self.estimator(mode    = session,
                                                options = self.estimator_options) 
                # Set runtime options globally
                # self.estimator.options.default_shots = numshots  # default for all future runs
                if method == 'SPSA' :
                    #from qiskit_algorithms.optimizers import SPSA
                    from qiskit_optimization.optimizers import SPSA

                    
                    if calibrate_spsa:
                        print('Running SPSA calibration...')
                        a,c = SPSA.calibrate(self.cost, init_params)
                        minimizer_options.update({'learning_rate':a, 'perturbation':c})
                        
                    opt = SPSA(callback  = self.callback_spsa,
                            **minimizer_options)
                    print(f'SPSA settings {opt.settings}')
                    try:
                        result = opt.minimize(self.cost, x0=init_params,
                                            bounds=bounds)
                        
                    except OptimizationStop:
                        # SPSA should return normally when callback returns True,
                        # but if it raises, convert history to OptimizeResult
                        res = OptimizeResult()
                        if len(self.history.fun) > 0:
                            best_idx = int(np.argmin(self.history.fun))
                            res.x = np.asarray(self.history.x[best_idx])
                            res.fun = float(self.history.fun[best_idx])
                            res.message = 'SPSA stopped by user; returned best history entry.'
                            
                        else:
                            res.x = init_params
                            res.fun = None
                            res.message = 'SPSA stopped by user; no history available.'
                            res.last_avg = opt.last_avg
                        result = res

                else:
                    try:
                        result = minimize(fun      = self.cost,
                                x0       = init_params,
                                method   = method,
                                tol      = tol,
                                bounds   = bounds,
                                options  = minimizer_options,
                                callback = self.callback)
                        
                    except OptimizationStop:
                    # build a sensible OptimizeResult from history
                        res = OptimizeResult()
                        if len(self.history.fun) > 0:
                            best_idx = int(np.argmin(self.history.fun))
                            res.x = np.asarray(self.history.x[best_idx])
                            res.fun = float(self.history.fun[best_idx])
                            res.message = 'Optimization stopped by user; returned best history entry.'
                        else:
                            res.x = init_params
                            res.fun = None
                            res.message = 'Optimization stopped by user; no history available.'
                        return res, self.history
        
        return result, self.history
       
        

    


        


