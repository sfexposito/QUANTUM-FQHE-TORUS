# Copyright: Tecnalia: Research & Innovation 2025
# Author: Raúl Ignacio Guerrero Avilés
# If you edit this file. Please add your affiliation and author too.

from qiskit.providers import BackendV2
import numpy as np
from contextlib import nullcontext
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from scipy.optimize import minimize, OptimizeResult
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit_ibm_runtime import EstimatorV2 , EstimatorOptions
from qiskit_ibm_runtime import SamplerV2 , SamplerOptions
from qiskit_ibm_runtime import Session
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import PassManager
from qiskit.transpiler import generate_preset_pass_manager
import os, pickle, rustworkx
from collections import defaultdict
import copy
from numpy.typing import ArrayLike
from typing import Any, Callable, Literal, Optional, TypedDict
from collections.abc import Sequence
from qiskit.transpiler import InstructionProperties
from qiskit_experiments.library import (
    T1,
    T2Hahn,
    LocalReadoutError,
    StandardRB,
)
from qiskit_experiments.framework import BatchExperiment, ParallelExperiment


class OptimizationStop(Exception):
    """Internal exception used to stop SciPy optimizers gracefully."""
    pass

class CalibrationRedundancy(ValueError):
    """Raised when mutually exclusive SPSA inputs are provided."""
    pass

class history:
    """Recorded parameter vectors and objective values from the optimizer callbacks."""
    def __init__(self) -> None:
        self.fun = []
        self.x = []
        self.energy = []
        self.K_outside = []
        # store raw OptimizeResult / intermediate callback objects when available
        self.opt_results = []
        self.spsa_settings = []
        # Extended SPSA history; backward compatible with existing fields.
        self.accepted = []
        self.proposed_parameters = []
        self.proposed_cost = []
        self.step_norm = []
        self.nfev = []
        self.best_so_far = []
        self.initial_parameters = None
        self.initial_cost = None
        self.best_parameters = None
        self.best_cost = None
        self.last_parameters = None
        self.last_cost = None
        self.final_optimizer_parameters = None

# Configuration and optional schedule construction for ADAPT-VQD.
# This is NOT another SPSA optimizer; VQD.run executes Qiskit's SPSA.
@dataclass
class SPSAControl:
    """Control the optional per-iteration SPSA sequences, blocking and step sizes."""
    schedule: str = "fixed"          # fixed / continuous / auto
    blocking: bool = True
    allowed_increase: float | None = 0.0
    trust_region: bool = True
    max_step_norm: float | None = 0.10
    learning_rate_a: float | None = None
    initial_learning_rate_a: float | None = None
    perturbation_c: float | None = None
    initial_perturbation_c: float | None = None
    stability_A: float = 0.0
    alpha: float = 0.602
    gamma: float = 0.101
    resamplings: int = 1
    last_avg: int = 1

    def validate(self) -> None:
        """Check positivity, schedule choices and trust-region consistency."""
        if self.schedule not in {"fixed", "continuous", "auto"}:
            raise ValueError("spsa_schedule must be fixed, continuous, or auto")
        if not self.blocking and self.allowed_increase is not None:
            # This has no effect without blocking, but is legal to configure.
            pass
        if self.allowed_increase is not None and self.allowed_increase < 0:
            raise ValueError("spsa_allowed_increase must be >= 0 or None")
        if self.max_step_norm is not None:
            if self.max_step_norm <= 0:
                raise ValueError("spsa_max_step_norm must be positive")
            if not self.trust_region:
                raise ValueError("A rigorous max_step_norm requires spsa_trust_region=True")
        for name in ("learning_rate_a", "perturbation_c", "alpha", "gamma"):
            val = getattr(self, name)
            if val is None and name in ("learning_rate_a", "perturbation_c"):
                if self.schedule != 'auto':
                    raise ValueError(f"{name} must be supplied for fixed/continuous sequences")
                continue
            if val is None or val <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("initial_learning_rate_a", "initial_perturbation_c"):
            val = getattr(self, name)
            if val is not None and val <= 0:
                raise ValueError(f"{name} must be positive when provided")
        if self.stability_A < 0:
            raise ValueError("stability_A must be nonnegative")
        if self.resamplings < 1 or self.last_avg < 1:
            raise ValueError("resamplings and last_avg must be positive")

    def schedules(self, objective: Callable[[ArrayLike], float], x0: ArrayLike, *, maxiter: int, step_offset: int, initial: bool) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return the concrete sequences and provenance used by one SPSA run.

        ``continuous`` carries the schedule index between ADAPT rounds;
        ``fixed`` restarts the exponent at each round, not the calibration.
        ``auto`` requests Qiskit's stochastic calibration at x0, but still
        applies the step ceiling when enabled.
        """
        self.validate()
        if maxiter < 1:
            raise ValueError("maxiter must be >= 1")
        start_index = (step_offset if self.schedule == "continuous" else 0)
        indices = np.arange(start_index+1, start_index+maxiter+1, dtype=float)
        if self.schedule == "auto":
            from qiskit_optimization.optimizers import SPSA
            eta_gen, eps_gen = SPSA.calibrate(objective, np.asarray(x0, dtype=float))
            eta_it, eps_it = eta_gen(), eps_gen()
            # For auto mode, calibration yields a fresh pair of sequences for
            # every call, so the continuous step_offset is intentionally unused.
            learning = np.array([next(eta_it) for _ in range(maxiter)], dtype=float)
            perturb = np.array([next(eps_it) for _ in range(maxiter)], dtype=float)
        else:
            a = self.initial_learning_rate_a if (initial and self.initial_learning_rate_a is not None) else self.learning_rate_a
            c = self.initial_perturbation_c if (initial and self.initial_perturbation_c is not None) else self.perturbation_c
            learning = a / (self.stability_A+indices)**self.alpha
            perturb = c / indices**self.gamma
        if self.max_step_norm is not None:
            learning = np.minimum(learning, self.max_step_norm)
        if not np.all(np.isfinite(learning)) or not np.all(np.isfinite(perturb)):
            raise RuntimeError("Nonfinite SPSA schedule encountered")
        return learning, perturb, {
            'schedule': self.schedule,
            'step_offset': int(start_index),
            'blocking': self.blocking,
            'allowed_increase': self.allowed_increase,
            'trust_region': self.trust_region,
            'max_step_norm': self.max_step_norm,
            'resamplings': self.resamplings,
            'last_avg': self.last_avg,
            'learning_rate': learning.tolist(),
            'perturbation': perturb.tolist(),
        }


class SPSASettings(TypedDict):
    """Learning-rate and perturbation schedules indexed by iteration."""
    learning_rate: ArrayLike
    perturbation: ArrayLike

class MomentumPenalty(TypedDict):
    """Configuration of the momentum-sector penalty."""
    K_target: int
    L: int
    weight: float

class VQD :
    """Sequential variational optimization with overlap deflation and optional momentum targeting.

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
        Runtime settings for energy measurements.
    sampler : StatevectorSampler or type[SamplerV2]
        Local sampler instance or Runtime sampler class for momentum and overlap measurements.
    k : int
        Number of states to optimize sequentially.
    betas : list of float, optional
        Penalty per previous state, in the same energy units as the Hamiltonian.
    sampler_options : SamplerOptions, optional
        Runtime options for sampled observables.
    do_benchmarking : bool
        Enable calibration-based selection of hardware operations and layout.
    target_momentum : int, optional
        Override the magnetic-momentum sector inferred from the consecutive
        leading X gates. The integer must lie in [0, num_qubits).
    """
    def __init__(self, ansatz:QuantumCircuit, hamiltonian:SparsePauliOp,
                 estimator: StatevectorEstimator | type[EstimatorV2],
                 sampler: StatevectorSampler | type[SamplerV2],
                 k:int=1,
                 betas: list[float] | None=None,
                 transpiler:Optional[PassManager]=None,
                 estimator_options:Optional[EstimatorOptions]=None,
                 sampler_options:Optional[SamplerOptions]=None,
                 backend: BackendV2 | None=None,
                 do_benchmarking:bool=False,
                 *,
                 target_momentum: int | None = None) -> None:
        if k < 1:
            raise ValueError("k must be at least one.")
        if betas is not None and len(betas) < k - 1:
            raise ValueError("At least k - 1 deflation weights are required.")
        if target_momentum is not None and (
            isinstance(target_momentum, bool) or not isinstance(target_momentum, (int, np.integer))
            or not 0 <= target_momentum < ansatz.num_qubits
        ):
            raise ValueError("target_momentum must be an integer in [0, num_qubits).")

        self._ansatz = ansatz
        self._ansatz_raw = ansatz
        self._hamiltonian = hamiltonian
        self._hamiltonian_raw = hamiltonian
        self._transpiler = transpiler
        self._spsa_calibration = None
        self._history_ckpt_path = None
        self._scipy_evaluations = None
        self._optimizer_label = "SciPy"
        self._spsa_reports_perturbations = False
        self._do_benchmarking = do_benchmarking
        self.K_objetive = self.get_K(ansatz) if target_momentum is None else int(target_momentum)
        self.K_weight = None

        self._betas = [1.0] * k if betas is None else betas
        self.estimator = estimator
        if isinstance(estimator, type) and issubclass(estimator, EstimatorV2):
            if backend is None:
                raise TypeError("A backend is required with EstimatorV2.")
            self.backend = backend
            if do_benchmarking:
                self._init_benchmarking()
            else:
                if transpiler is None:
                    raise TypeError("A pass manager is required with EstimatorV2 when benchmarking is disabled.")
                self._apply_pass_manager(transpiler)
        elif not isinstance(estimator, StatevectorEstimator):
            raise TypeError("Use a StatevectorEstimator instance or an EstimatorV2 class.")

        self.sampler = sampler
        self._k = k
        self._step = 0
        self._prev_states = []
        self.history = []
        self.estimator_options = estimator_options
        self.sampler_options = sampler_options

    def _apply_pass_manager(self, manager: PassManager) -> None:
        self._transpiler = manager
        self._ansatz = manager.run(self._ansatz_raw)
        self._hamiltonian = self._hamiltonian_raw.apply_layout(self._ansatz.layout)

    def _init_benchmarking(self):
        self.qubits_list = list(range(self.backend.num_qubits))
        coupling_graph = self.backend.coupling_map.graph.to_undirected(multigraph=False)

        # Get unidirectional coupling map
        self.one_dir_coupling_map = coupling_graph.edge_list()

        # Get layered coupling map
        edge_coloring = rustworkx.graph_bipartite_edge_color(coupling_graph)
        layered_coupling_map = defaultdict(list)
        for edge_idx, color in edge_coloring.items():
            layered_coupling_map[color].append(
                coupling_graph.get_edge_endpoints_by_index(edge_idx)
            )
        layered_coupling_map = [
            sorted(layered_coupling_map[i])
            for i in sorted(layered_coupling_map.keys())
        ]

        ### SETTING THE EXPERIMENTS ###
        # Create T1 experiments on all qubit in parallel
        t1_exp = ParallelExperiment(
            [
                T1(
                    physical_qubits=[qubit],
                    delays=[1e-6, 20e-6, 40e-6, 80e-6, 200e-6, 400e-6],
                )
                for qubit in self.qubits_list
            ],
            self.backend,
            analysis=None,
        )

        # Create T2-Hahn experiments on all qubit in parallel
        t2_exp = ParallelExperiment(
            [
                T2Hahn(
                    physical_qubits=[qubit],
                    delays=[1e-6, 20e-6, 40e-6, 80e-6, 200e-6, 400e-6],
                )
                for qubit in self.qubits_list
            ],
            self.backend,
            analysis=None,
        )

        # Create readout experiments on all qubit in parallel
        readout_exp = LocalReadoutError(self.qubits_list)

        # Create single-qubit RB experiments on all qubit in parallel
        singleq_rb_exp = ParallelExperiment(
            [
                StandardRB(
                    physical_qubits=[qubit], lengths=[10, 100, 500], num_samples=10
                )
                for qubit in self.qubits_list
            ],
            self.backend,
            analysis=None,
        )

        # Create two-qubit RB experiments on the three layers of disjoint edges of the heavy-hex
        twoq_rb_exp_batched = BatchExperiment(
            [
                ParallelExperiment(
                    [
                        StandardRB(
                            physical_qubits=pair,
                            lengths=[10, 50, 100],
                            num_samples=10,
                        )
                        for pair in layer
                    ],
                    self.backend,
                    analysis=None,
                )
                for layer in layered_coupling_map
            ],
            self.backend,
            flatten_results=True,
            analysis=None,
        )

        # Prepare characterization experiments
        batches = [t1_exp, t2_exp, readout_exp, singleq_rb_exp, twoq_rb_exp_batched]
        self.batches_exp = BatchExperiment(batches, self.backend)  # , analysis=None)

    def benchmarking(self, session: Session) -> PassManager:
        """Run the configured hardware benchmarks and return a calibrated pass manager."""
        run_options = {"shots": 1024, "dynamic": False}
        sampler = SamplerV2(mode=session)
        sampler.options.environment.job_tags = ["benchmarking"]

        # Run characterization experiments
        batches_exp_data = self.batches_exp.run(
            sampler=sampler, **run_options
        ).block_for_results()

        records = batches_exp_data.analysis_results(dataframe=True)
        target = copy.deepcopy(self.backend.target)
        qubit_properties = target.qubit_properties
        for record in records.itertuples(index=False):
            if record.name == "Local Readout Mitigator":
                for qubit in range(target.num_qubits):
                    matrix = record.value.assignment_matrix([qubit])
                    error = (matrix[0, 1] + matrix[1, 0]) / 2
                    self._update_target_error(target, "measure", (qubit,), error)
            elif record.name in {"EPG_sx", "EPG_x", "EPG_cz", "T1", "T2"}:
                qubits = tuple(component.index for component in record.components)
                value = float(getattr(record.value, "nominal_value", record.value))
                if not np.isfinite(value):
                    continue
                if record.name in {"T1", "T2"}:
                    if qubit_properties is not None:
                        properties = qubit_properties[qubits[0]]
                        if properties is not None:
                            setattr(properties, record.name.lower(), value)
                else:
                    gate = record.name.removeprefix("EPG_")
                    if gate == "cz" and gate in target and qubits not in target[gate]:
                        qubits = qubits[::-1]
                    self._update_target_error(target, gate, qubits, value)
        if qubit_properties is not None:
            target.qubit_properties = qubit_properties
        return generate_preset_pass_manager(target=target, optimization_level=3)

    @staticmethod
    def _update_target_error(target, gate: str, qubits: tuple[int, ...], error: float) -> None:
        if gate in target and qubits in target[gate]:
            previous = target[gate][qubits]
            duration = previous.duration if previous is not None else None
            target.update_instruction_properties(
                instruction=gate, qargs=qubits, properties=InstructionProperties(duration=duration, error=error)
            )

    def _setup_history_checkpoint(self,
                                 filepath: str):
        """Create a fresh parameter and objective checkpoint for this run."""
        if not filepath.endswith(('.pkl', '.pickle')):
            filepath += '.pkl'
        self._history_ckpt_path = filepath
        data_history ={
            f"step {k}": {'x': [], 'fun': []} for k in range(self._k)
        }
        # Creates new data history dict
        with open(filepath, "wb") as f:
            pickle.dump(data_history, f)
        print(f"[VQD] New checkpoint created in {os.path.abspath(filepath)}")

    def _flush_history_checkpoint(self,
                                  x,
                                  fun,
                                  step,
                                  ):
        """
        Saves x and fun history to the checkpoint file, if configured.
        It is called from the callbacks in each iteration.
        """
        if self._history_ckpt_path is None:
            return
        try:
            with open(self._history_ckpt_path,"rb") as f:
                data_history = pickle.load(f)
            data_history[f"step {step}"]['x'].append(x) # Parameters
            data_history[f"step {step}"]['fun'].append(fun) # Cost value
            with open(self._history_ckpt_path, "wb") as f:
                pickle.dump(data_history, f)
        except Exception as e:
            # Exception does not kill the optimization proccess
            print(f"\n[VQD][WARNING] Error while saving history checkpoint: {e}"
                  f"\nstep: {step}, iter: {self._iter_count}")
    
    def write_log(self, message: str) -> None:
        """Append a progress message to the active solver log."""
        if getattr(self, "logfile", None) is None:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        with open(self.logfile, "a", buffering=1) as f:
            f.write(f"{timestamp} | {message}\n")
            f.flush()
            os.fsync(f.fileno())

    def get_K(self, circuit: QuantumCircuit) -> int:
        """Infer the target magnetic momentum from the initial consecutive X instructions."""
        x_qubits = []

        for instruction in circuit.data:
            if instruction.operation.name == 'x':
                q = circuit.find_bit(instruction.qubits[0]).index
                x_qubits.append(q)
            else:
                break
        return sum(x_qubits) % circuit.num_qubits

    def sample_K(self, parameters: ArrayLike) -> float:

        """Return the sampled fraction of bitstrings outside the initial root's momentum sector."""
        qc = self._ansatz_raw.copy()
        qc.measure_all()

        if self._transpiler is not None:
            qc = self._transpiler.run(qc)

        result = self.sampler.run(
            [(qc, parameters)]
        ).result()[0]

        counts = result.data.meas.get_counts()

        L = self._ansatz_raw.num_qubits
        outside = 0
        total = sum(counts.values())

        for bitstring, count in counts.items():

            K = sum(
                j * int(nj)
                for j, nj in enumerate(bitstring[::-1])
            ) % L

            if K != self.K_objetive:
                outside += count

        return outside / total

    @staticmethod
    def _evaluation_key(parameters: ArrayLike, cost: float) -> tuple[bytes, float]:
        return np.asarray(parameters, dtype=float).reshape(-1).tobytes(), float(cost)

    def callback(self, intermediate_result: OptimizeResult) -> None:
        """Record a SciPy callback with diagnostics from its objective evaluation."""
        self._iter_count += 1
        self.write_log(f"Callback called, iteration: {self._iter_count}")
        x = np.asarray(getattr(intermediate_result, "x", intermediate_result), dtype=float).copy()
        cost = getattr(intermediate_result, "fun", None)
        evaluations = self._scipy_evaluations
        if cost is None:
            cost = self.cost(x)
            energy, k_outside = self.current_energy, self.current_K_outside
        elif evaluations is not None:
            energy, k_outside = evaluations.get(self._evaluation_key(x, cost), (None, None))
        else:
            energy, k_outside = None, None

        trace = self.history[self._step]
        trace.x.append(x)
        trace.fun.append(cost)
        trace.energy.append(energy)
        trace.K_outside.append(k_outside)
        trace.opt_results.append(intermediate_result)
        self._flush_history_checkpoint(x=x, fun=cost, step=self._step)

        label = self._optimizer_label
        previous = trace.fun[-2] if len(trace.fun) > 1 else 0.0
        diff = previous - cost
        cost_str = f"Cost: {cost:.8f}"
        energy_str = f"Energy: {energy:.8f}" if energy is not None else "Energy: N/A"
        momentum_str = f" K_out: {k_outside:.6f}" if k_outside is not None else ""
        total = self.maxiter or 0
        if total > 0:
            fraction = min(1.0, self._iter_count / total)
            filled = int(round(40 * fraction))
            bar = "#" * filled + "-" * (40 - filled)
            progress = f"{self._iter_count}/{total} [{bar}] {int(100 * fraction)}%"
        else:
            progress = str(self._iter_count)
        print(f"\r{label} Iter {progress} {cost_str} diff: {diff} {energy_str}{momentum_str} ",
              end="", flush=True)
        if total > 0 and self._iter_count >= total:
            print()
        self._check_stop()

    def _check_stop(self) -> None:
        sentinel = Path("STOP")
        if not sentinel.is_file():
            return
        try:
            sentinel.unlink()
        except FileNotFoundError:
            return
        self._stop_requested = True
        raise OptimizationStop("STOP file found. Stopping optimization.")

    def callback_spsa(self, nfev: int, parameters: np.ndarray, value: float, stepsize: float, accepted: bool) -> bool:
        """Record the SPSA iteration and return the callback stop flag."""
        self._check_stop()

        extended = bool(getattr(self, '_spsa_extended', False))
        accepted = bool(accepted)
        if not extended and not accepted:
            # Preserve original default behavior for callers without SPSA options.
            return False
        self._iter_count += 1  # Attempts, not just accepted steps.
        h = self.history[self._step]
        proposed = np.asarray(parameters, dtype=float).reshape(-1).copy()

        if extended:
            cache = self._spsa_eval_cache
            key = proposed.tobytes()
            if key not in cache:
                self._spsa_loss(proposed)
            proposed_score = cache[key]
            if accepted:
                self._spsa_incumbent_x = proposed.copy()
                self._spsa_incumbent_score = dict(proposed_score)
            incumbent_x = self._spsa_incumbent_x.copy()
            incumbent_score = self._spsa_incumbent_score
            fun = float(incumbent_score['cost'])
            energy = incumbent_score['energy']
            k_outside = incumbent_score['K_outside']
            h.proposed_parameters.append(proposed.copy())
            h.proposed_cost.append(float(proposed_score['cost']))
            h.step_norm.append(float(stepsize))
            h.accepted.append(accepted)
            h.nfev.append(int(nfev))
            if fun < self._spsa_best_score['cost']:
                self._spsa_best_score = dict(incumbent_score)
                self._spsa_best_x = incumbent_x.copy()
            h.best_so_far.append(float(self._spsa_best_score['cost']))
            h.x.append(incumbent_x)
            h.fun.append(fun)
            h.energy.append(energy)
            h.K_outside.append(k_outside)
            h.last_parameters = incumbent_x.copy()
            h.last_cost = fun
        else:
            try:
                fun = float(value)
            except (TypeError, ValueError):
                fun = None
            perturbation_mean = self._spsa_reports_perturbations
            energy = None if perturbation_mean else self.current_energy
            k_outside = None if perturbation_mean else self.current_K_outside
            h.fun.append(fun)
            h.energy.append(energy)
            h.K_outside.append(k_outside)
            h.x.append(proposed)

        record = {'xk': proposed, 'fx': value, 'nfev': nfev, 'accepted': accepted}
        if self._spsa_reports_perturbations:
            record['cost_source'] = 'perturbation_mean'
        h.opt_results.append(record)
        self._flush_history_checkpoint(x=h.x[-1], fun=fun, step=self._step)

        previous = h.fun[-2] if len(h.fun) > 1 else fun
        diff = previous - fun if previous is not None and fun is not None else float('nan')
        cost_label = 'Perturbation mean' if self._spsa_reports_perturbations else 'Cost'
        cost_str = f'{cost_label}: {fun:.8f}' if fun is not None else f'{cost_label}: N/A'
        energy_str = f'Energy: {energy:.8f}' if energy is not None else 'Energy: N/A'
        k_str = f' K_out: {k_outside:.6f}' if k_outside is not None else ''
        acc_str = (' [blocked]' if not accepted else '') if extended else ''
        total = self.maxiter or 0
        if total:
            frac = min(1.0, self._iter_count / total)
            filled = int(round(40 * frac))
            bar = '#' * filled + '-' * (40-filled)
            print(f'\rSPSA Iter {self._iter_count}/{total} [{bar}] '
                  f'{int(100*frac)}% {cost_str} diff: {diff} '
                  f'{energy_str}{k_str}{acc_str} ', end='', flush=True)
            if self._iter_count >= total:
                print()
        else:
            print(f'\rSPSA Iter {self._iter_count} {cost_str} diff: {diff} '
                  f'{energy_str}{k_str}{acc_str} ', end='', flush=True)
        return False

    def _run_spsa_extended(self, init_params, maxiter, bounds,
                           spsa_options, spsa_settings=None, start_iter=0,
                           save_calibration=None, session=None):
        """Protected SPSA through the native VQD engine and callback.

        Learning-rate and perturbation sequences are calibrated by Qiskit
        around x0 unless explicit spsa_settings are supplied. There are NO
        hard-coded rates. The step ceiling merely clips calibrated rates
        when trust_region=True (Qiskit normalizes the update direction).
        """
        from qiskit_optimization.optimizers import SPSA
        valid = {'blocking', 'allowed_increase', 'trust_region',
                 'max_step_norm', 'resamplings', 'last_avg'}
        unknown = set(spsa_options) - valid
        if unknown:
            raise ValueError(f'Unknown spsa_options: {sorted(unknown)}')
        blocking = bool(spsa_options.get('blocking', False))
        trust = bool(spsa_options.get('trust_region', False))
        ceiling = spsa_options.get('max_step_norm', None)
        if ceiling is not None and (not trust or float(ceiling) <= 0):
            raise ValueError('max_step_norm requires trust_region=True and a positive limit')

        x0 = np.asarray(init_params, dtype=float).reshape(-1).copy()
        h = self.history[self._step]
        self._spsa_extended = True
        self._spsa_eval_cache = {}
        n_eval = [0]

        def loss(x):
            x = np.asarray(x, dtype=float).reshape(-1)
            n_eval[0] += 1
            value = float(np.real(self.cost(x)))
            h_energy = self.current_energy
            h_k = self.current_K_outside
            self._spsa_eval_cache[x.tobytes()] = {
                'cost': value,
                'energy': None if h_energy is None else float(np.real(h_energy)),
                'K_outside': None if h_k is None else float(h_k),
            }
            return value

        self._spsa_loss = loss
        h.initial_parameters = x0.copy()
        h.initial_cost = loss(x0)
        self._spsa_incumbent_x = x0.copy()
        self._spsa_incumbent_score = dict(self._spsa_eval_cache[x0.tobytes()])
        self._spsa_best_x = x0.copy()
        self._spsa_best_score = dict(self._spsa_incumbent_score)
        h.best_parameters = x0.copy()
        h.best_cost = h.initial_cost
        h.last_parameters = x0.copy()
        h.last_cost = h.initial_cost

        if spsa_settings is None:
            calib = self._calibrate_spsa(maxiter=maxiter, init_params=x0,
                                        savefile=save_calibration, session=session,
                                        K_weight=self.K_weight, objective=loss)
            learning = np.asarray(calib['learning_rate'], dtype=float)
            perturb = np.asarray(calib['perturbation'], dtype=float)
            provenance = 'qiskit_calibrated_at_round_start'
        else:
            learning = np.asarray(spsa_settings['learning_rate'][start_iter:start_iter+maxiter], dtype=float)
            perturb = np.asarray(spsa_settings['perturbation'][start_iter:start_iter+maxiter], dtype=float)
            provenance = 'user_supplied_sequences'
        if len(learning) != maxiter or len(perturb) != maxiter:
            raise ValueError('SPSA sequences must provide maxiter values')
        if ceiling is not None:
            learning = np.minimum(learning, float(ceiling))
        if not (np.all(np.isfinite(learning)) and np.all(np.isfinite(perturb))):
            raise ValueError('SPSA sequences must be finite')
        if np.any(learning <= 0) or np.any(perturb <= 0):
            raise ValueError('SPSA sequences must be positive')
        h.spsa_settings.append({
            'source': provenance,
            'learning_rate': learning.tolist(),
            'perturbation': perturb.tolist(),
            'blocking': blocking,
            'allowed_increase': spsa_options.get('allowed_increase', None),
            'trust_region': trust,
            'max_step_norm': ceiling,
            'resamplings': spsa_options.get('resamplings', 1),
            'last_avg': spsa_options.get('last_avg', 1),
        })
        optimizer = SPSA(
            maxiter=maxiter,
            learning_rate=learning,
            perturbation=perturb,
            blocking=blocking,
            allowed_increase=spsa_options.get('allowed_increase', None) if blocking else None,
            trust_region=trust,
            resamplings=spsa_options.get('resamplings', 1),
            last_avg=spsa_options.get('last_avg', 1),
            callback=self.callback_spsa,
        )
        try:
            result = optimizer.minimize(loss, x0=x0, bounds=bounds)
        except OptimizationStop:
            result = OptimizeResult(x=self._spsa_incumbent_x.copy(),
                                    fun=self._spsa_incumbent_score['cost'],
                                    message='Stopped by STOP sentinel', success=False,
                                    nfev=n_eval[0])
        finally:
            self._spsa_extended = False
            if self._iter_count and self._iter_count < maxiter:
                print()
        # If last_avg > 1, Qiskit may return an averaged vector different
        # from any accepted iterate. It is a valid best candidate ONLY after
        # evaluating the true objective at that returned vector.
        if int(spsa_options.get('last_avg', 1)) > 1:
            final_x = np.asarray(result.x, dtype=float).reshape(-1)
            final_cost = loss(final_x)
            if final_cost < self._spsa_best_score['cost']:
                self._spsa_best_x = final_x.copy()
                self._spsa_best_score = dict(self._spsa_eval_cache[final_x.tobytes()])
        h.best_parameters = self._spsa_best_x.copy()
        h.best_cost = float(self._spsa_best_score['cost'])
        h.last_parameters = self._spsa_incumbent_x.copy()
        h.last_cost = float(self._spsa_incumbent_score['cost'])
        h.final_optimizer_parameters = np.asarray(result.x, dtype=float).copy()
        return result

    def calculate_overlaps(self, parameters: ArrayLike) -> np.ndarray:
        # ansatz, prev_circuits, parameters, sampler):

        """Return squared overlaps with the previously prepared states in deflation order."""
        def create_fidelity_circuit(circuit_1, circuit_2):
            if len(circuit_1.clbits) > 0:
                circuit_1.remove_final_measurements()
            if len(circuit_2.clbits) > 0:
                circuit_2.remove_final_measurements()

            circuit = circuit_1.compose(circuit_2.inverse())
            circuit.measure_all()
            return circuit

        overlaps = []

        # for prev_circuit in prev_circuits:
        for prev_circuit in self._prev_states:

            if isinstance(self.estimator, StatevectorEstimator):
                from qiskit.quantum_info import Statevector
                psi = Statevector.from_instruction(self._ansatz_raw.assign_parameters(parameters))
                phi = Statevector.from_instruction(prev_circuit)
                overlap = np.abs(np.vdot(phi.data, psi.data))**2
            else:
                fidelity_circuit = create_fidelity_circuit(self._ansatz_raw, prev_circuit)
                if self._transpiler is not None:
                    if self.savefile is not None:
                        self.write_log('Transpiling fidelity circuit for overlap calculation...')
                        fidelity_circuit = self._transpiler.run(fidelity_circuit)
                        self.write_log('Transpiling fidelity circuit for overlap calculation finished...')
                    else:
                        fidelity_circuit = self._transpiler.run(fidelity_circuit)
                sampler_job = self.sampler.run([(fidelity_circuit, parameters)])
                meas_data = sampler_job.result()[0].data.meas

                counts_0 = meas_data.get_int_counts().get(0, 0)
                shots = meas_data.num_shots
                overlap = counts_0 / shots
            overlaps.append(overlap)

        return np.array(overlaps)
    
    def cost(self, parameters: ArrayLike) -> float:

        """Evaluate energy plus prior-state overlap and active sampled momentum penalties."""
        total_cost = 0
        obs = self._hamiltonian

        if self._step > 0:
            # overlaps = self.calculate_overlaps(self._ansatz, self._prev_states, parameters, self.sampler)
            overlaps = self.calculate_overlaps(parameters)
            total_cost = np.sum([np.real(self._betas[state] * overlap) for state, overlap in enumerate(overlaps)])

        K_penalty = 0
        K_outside = None
        if self.K_weight is not None:
            K_outside = self.sample_K(parameters)
            K_penalty = self.K_weight * K_outside
        self.current_K_outside = K_outside

        pub =  (self._ansatz, [obs], [parameters])
        result = self.estimator.run(pubs=[pub]).result()
        energy = result[0].data.evs[0]

        fun = energy + total_cost + K_penalty

        self.current_energy = np.real(energy)
        if self._scipy_evaluations is not None:
            self._scipy_evaluations[self._evaluation_key(parameters, fun)] = (
                self.current_energy, K_outside
            )
        return fun
    

    def calibrate_spsa(self, maxiter: int, init_params: ArrayLike) -> SPSASettings:
        """Calibrate SPSA for a starting point and return reusable schedules.

        Parameters
        ----------
        maxiter : int
            Number of learning-rate and perturbation values to generate.
        init_params : array_like
            Starting angles in the logical circuit's parameter order.

        Returns
        -------
        SPSASettings
            Sequences to pass as `spsa_settings` to `run` on a fresh solver.

        Notes
        -----
        Use a local statevector solver to calibrate an energy objective offline.
        With a Runtime backend, calibration evaluates the circuit on that
        backend. The `run(calibrate_spsa=True)` workflow calibrates in the
        optimization session and supports its benchmarking and sampler settings.
        """
        return self._calibrate_spsa(maxiter=maxiter, init_params=init_params)

    def _calibrate_spsa(self, maxiter: int, init_params: ArrayLike, savefile: Optional[str] = None, session: Session | None=None, K_weight: float | None = None, objective: Callable[[ArrayLike], float] | None=None) -> dict[str, Any]:

        """Generate and store the requested number of SPSA learning-rate and perturbation values."""
        if self.K_weight is None:
            self.K_weight = K_weight

        from qiskit_optimization.optimizers import SPSA

        objective = self.cost if objective is None else objective
        needs_session = not isinstance(self.estimator, StatevectorEstimator) and session is None
        if needs_session and self._do_benchmarking:
            raise ValueError("Use run(calibrate_spsa=True) to benchmark and calibrate in the same session.")

        print('Running SPSA calibration...')
        if not needs_session:
            a, c = SPSA.calibrate(objective, init_params)
        else:
            estimator, sampler = self.estimator, self.sampler
            estimator_class = estimator if isinstance(estimator, type) else type(estimator)
            sampler_class = sampler if isinstance(sampler, type) else type(sampler)
            with Session(backend=self.backend) as calibration_session:
                try:
                    self.estimator = estimator_class(mode=calibration_session, options=self.estimator_options)
                    self.sampler = sampler_class(mode=calibration_session, options=self.sampler_options)
                    a, c = SPSA.calibrate(objective, init_params)
                finally:
                    self.estimator, self.sampler = estimator, sampler

        a_gen, c_gen = a(), c()
        learning_rate = np.array([next(a_gen) for _ in range(maxiter)])
        perturbation  = np.array([next(c_gen) for _ in range(maxiter)])

        self._spsa_calibration = {'maxiter': maxiter, 'learning_rate': learning_rate,'perturbation': perturbation}

        if savefile is not None:
            print(f'Saving calibration in: {savefile}')
            with open(savefile,'wb') as f:
                pickle.dump(self._spsa_calibration,f)

        return self._spsa_calibration
    
    @staticmethod
    def _spsa_phases(maxiter: int, trust_region: bool | int | None) -> list[tuple[int, bool]]:
        if trust_region is None:
            return [(maxiter, False)]
        if isinstance(trust_region, bool):
            return [(maxiter, trust_region)]
        if isinstance(trust_region, int) and 0 <= trust_region < maxiter:
            if trust_region == 0:
                return [(maxiter, True)]
            return [(trust_region, False), (maxiter - trust_region, True)]
        raise ValueError("trust_region must be a bool or an iteration from 0 to maxiter - 1.")

    @staticmethod
    def _slice_spsa_settings(settings: SPSASettings, start: int, length: int) -> SPSASettings:
        schedules = {}
        for name in ("learning_rate", "perturbation"):
            if name not in settings:
                raise ValueError(f"SPSA schedules require {name}.")
            values = np.asarray(settings[name], dtype=float)
            if values.ndim != 1 or len(values) < start + length:
                raise ValueError(f"{name} must supply at least {start + length} values.")
            values = values[start:start + length]
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"{name} must contain finite, positive values in the requested slice.")
            schedules[name] = values
        return schedules

    def _run_spsa(self, x, bounds, phases, settings, spsa_callback, *, record_settings):
        from qiskit_optimization.optimizers import SPSA

        self._spsa_reports_perturbations = spsa_callback == "termination"
        handler = {"termination_checker" if self._spsa_reports_perturbations else "callback": self.callback_spsa}
        offset = 0
        for steps, trust in phases:
            phase_settings = self._slice_spsa_settings(settings, offset, steps) if settings is not None else {}
            optimizer = SPSA(maxiter=steps, trust_region=trust, blocking=False, **phase_settings, **handler)
            if record_settings:
                self.history[self._step].spsa_settings.append(optimizer.settings)
            if not phase_settings:
                print('Running SPSA calibration...')
            result = optimizer.minimize(self.cost, x0=x, bounds=bounds)
            x = result.x
            offset += steps
        return result

    def _stopped_result(self, initial: ArrayLike) -> OptimizeResult:
        trace = self.history[self._step]
        if self._spsa_reports_perturbations:
            message = "Optimization stopped. Returning the last recorded vector without a direct objective."
            return OptimizeResult(x=trace.x[-1] if trace.x else initial, fun=None,
                                  message=message, success=False)
        evaluated = [(value, x) for value, x in zip(trace.fun, trace.x, strict=True) if value is not None]
        if evaluated:
            value, x = min(evaluated, key=lambda item: item[0])
            return OptimizeResult(x=x, fun=float(value), success=False,
                                  message="Optimization stopped. Returning the best recorded result.")
        return OptimizeResult(x=initial, fun=None, success=False,
                              message="Optimization stopped before any result was recorded.")

    def _measure_final_zne(self, session: Session, parameters: ArrayLike, index: int, savefile: str) -> None:
        # Keep the original single-state filename and distinguish results for multiple states.
        suffix = f"_state_{self._step + 1}" if self._k > 1 else ""
        path = Path(savefile).parent / f"zne_param_{index}{suffix}.pkl"
        print(f"Calculating ZNE for the last parameter. Saving in: {path}")
        estimator = EstimatorV2(mode=session, options={"default_shots": 4096, "resilience_level": 2})
        estimator.options.environment.job_tags = [f"ZNE param {index}"]
        pub = (self._ansatz, [self._hamiltonian], [parameters])
        estimate = estimator.run(pubs=[pub]).result()[0].data.evs
        with path.open("wb") as stream:
            pickle.dump(estimate, stream)
        self.write_log("ZNE finished and saved.")

    def run(
        self,
        params: Sequence[ArrayLike] | None = None,
        *,
        method: str = "COBYLA",
        maxiter: int = 200,
        tol: float = 1e-9,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        minimizer_options: dict[str, Any] | None = None,
        spsa_callback: Literal["callback", "termination"] = "callback",
        calibrate_spsa: bool = False,
        save_calibration: str | None = None,
        refine: bool | Sequence[bool] | None = None,
        start_iter: int = 0,
        spsa_settings: SPSASettings | None = None,
        use_previous: bool = False,
        savefile: str | None = None,
        trust_region: bool | int | None = None,
        zne_last: bool = False,
        K_weight: float | None = None,
        spsa_options: dict[str, Any] | None = None,
    ) -> tuple[list[OptimizeResult], list[history]]:
        """Run the Variational Quantum Deflation optimization.

        Parameters
        ----------
        params
            Zero or more parameter vectors in circuit order. States without a
            supplied vector start from random angles.
        method
            The validated methods are ``"COBYLA"`` (SciPy) and ``"SPSA"`` (Qiskit
            Optimization). Names are case-insensitive. Other SciPy methods
            are passed through to SciPy.
        maxiter
            Per-state budget. This counts objective evaluations for COBYLA and
            iterations for SPSA.
        tol
            Optimizer convergence tolerance.
        bounds
            Parameter bounds as ``(lower, upper)`` pairs for compatible SciPy
            optimizers. The pinned Qiskit SPSA implementation ignores bounds.
        minimizer_options
            Additional options passed to the selected optimizer.
        spsa_callback
            Standard SPSA records the evaluated updated point with
            ``"callback"``. With ``"termination"``, history records the
            perturbation mean around the pre-update point and the updated
            parameter vector. Energy and sector diagnostics are unavailable at
            that updated point.
        calibrate_spsa
            Whether to calibrate SPSA automatically before optimization.
        save_calibration
            Optional path where the SPSA calibration is stored.
        refine
            Selects which states optimize from their supplied vector. A single
            bool applies to all supplied states. By default supplied vectors are
            starts, or are reused without optimization if use_previous is true.
        start_iter
            Initial iteration offset when resuming an SPSA execution.
        spsa_settings
            Precomputed SPSA ``learning_rate`` and ``perturbation`` sequences.
        use_previous
            Reuse supplied states without optimizing those not marked for refinement.
        savefile
            Optional path used for checkpoints, execution logs and results.
        trust_region
            SPSA trust-region configuration. A bool applies it globally; an int
            indicates the iteration at which it is enabled.
        zne_last
            Apply zero-noise extrapolation to each final plain Runtime SPSA
            result. Requires savefile.
        K_weight
            Enable the sampled momentum penalty with this weight. By default
            the target is inferred from the root's consecutive leading X gates.
        spsa_options
            Optional protected-SPSA controls: blocking, allowed_increase,
            trust_region, max_step_norm, resamplings, last_avg. When supplied,
            Qiskit recalibrates automatically around the supplied initial
            vector unless spsa_settings is explicitly provided. Use the
            standard callback and set trust_region in spsa_options.

        Returns
        -------
        results
            Optimization result for each calculated state.
        histories
            Optimization history for each calculated state.
        """

        optimizer = method.upper()
        is_spsa = optimizer == "SPSA"
        runtime = not isinstance(self.estimator, StatevectorEstimator)
        estimator_class = self.estimator if isinstance(self.estimator, type) else type(self.estimator)
        sampler_class = self.sampler if isinstance(self.sampler, type) else type(self.sampler)
        if maxiter < 1:
            raise ValueError("maxiter must be positive.")
        if zne_last and (not runtime or not is_spsa or spsa_options is not None or savefile is None):
            raise ValueError("zne_last requires plain Runtime SPSA and a savefile.")

        starts = [] if params is None else list(params)
        supplied = min(len(starts), self._k)
        if refine is None:
            refine = not use_previous
        refinements = [bool(refine)] * supplied if isinstance(refine, (bool, np.bool_)) else list(refine)
        if len(refinements) < supplied:
            raise ValueError("Provide a refine flag for each supplied state.")
        for step in range(supplied):
            if refinements[step] or use_previous:
                start = np.asarray(starts[step], dtype=float)
                if start.shape != (self._ansatz_raw.num_parameters,) or not np.all(np.isfinite(start)):
                    raise ValueError(f"params[{step}] must contain one finite value per circuit parameter.")
                starts[step] = start

        options = {"disp": True} if minimizer_options is None else dict(minimizer_options)
        options.setdefault("maxiter", maxiter)
        phases = []
        settings = None
        needs_optimization = not use_previous or supplied < self._k or any(refinements[:supplied])
        if is_spsa and needs_optimization:
            if spsa_callback not in ("callback", "termination"):
                raise ValueError("spsa_callback must be 'callback' or 'termination'.")
            if start_iter < 0:
                raise ValueError("start_iter must be nonnegative.")
            if calibrate_spsa and spsa_settings is not None:
                raise CalibrationRedundancy("Choose calibration or supply spsa_settings.")
            if spsa_options is None:
                phases = self._spsa_phases(maxiter, trust_region)
                if spsa_settings is not None:
                    settings = self._slice_spsa_settings(spsa_settings, start_iter, maxiter)
                elif runtime and not calibrate_spsa:
                    if not {"learning_rate", "perturbation"} <= options.keys():
                        raise ValueError("Runtime SPSA requires calibrate_spsa=True or explicit SPSA schedules.")
                    settings = self._slice_spsa_settings(options, 0, maxiter)
                if runtime and calibrate_spsa and any(refinements[:supplied]):
                    raise ValueError("Supply spsa_settings when refining an existing Runtime SPSA state.")
            else:
                if spsa_callback != "callback":
                    raise ValueError("Use the standard callback with spsa_options.")
                if trust_region is not None and "trust_region" not in spsa_options:
                    if not isinstance(trust_region, bool):
                        raise ValueError("Use a boolean trust_region with spsa_options.")
                    spsa_options = {**spsa_options, "trust_region": trust_region}

        self.savefile = savefile
        self.logfile = None
        self._history_ckpt_path = None
        self._stop_requested = False
        self._optimizer_label = optimizer
        self.K_weight = K_weight
        self._spsa_extended = False
        self._spsa_reports_perturbations = False
        self._step = 0
        self._prev_states = []
        self.history = []
        self.maxiter = maxiter

        if savefile is not None:
            log_dir = Path(savefile).parent
            log_dir.mkdir(parents=True, exist_ok=True)
            self.logfile = log_dir / f"execution_log_{start_iter}_{start_iter + maxiter}.txt"
            self.write_log(f"VQD run started: method={optimizer}, start_iter={start_iter}, maxiter={maxiter}")
            self._setup_history_checkpoint(filepath=os.fspath(savefile))

        results = []
        for step in range(self._k):
            self._step = step
            self._iter_count = 0
            self._spsa_reports_perturbations = False
            self.history.append(history())
            if results:
                self._prev_states.append(self._ansatz_raw.assign_parameters(results[-1].x))
            if use_previous and step < supplied and not refinements[step]:
                print(f"Reusing state {step + 1}/{self._k} without optimization.")
                results.append(OptimizeResult(x=starts[step]))
                continue

            print(f"\nStarting {optimizer} for state {step + 1}/{self._k}.")
            if step < supplied and refinements[step]:
                initial = starts[step]
            else:
                initial = np.random.uniform(0, np.pi, size=self._ansatz.num_parameters)

            try:
                self._check_stop()
                context = Session(backend=self.backend) if runtime else nullcontext()
                with context as session:
                    if runtime:
                        self.estimator = estimator_class(mode=session, options=self.estimator_options)
                        self.sampler = sampler_class(mode=session, options=self.sampler_options)
                        if self._do_benchmarking:
                            self._apply_pass_manager(self.benchmarking(session=session))

                    if not is_spsa:
                        self._scipy_evaluations = {}
                        result = minimize(self.cost, x0=initial, method=method, tol=tol,
                                          bounds=bounds, options=options, callback=self.callback)
                    elif spsa_options is not None:
                        result = self._run_spsa_extended(
                            initial, maxiter, bounds, spsa_options, spsa_settings=spsa_settings,
                            start_iter=start_iter, save_calibration=save_calibration, session=session,
                        )
                    else:
                        schedules = settings
                        if calibrate_spsa or (schedules is None and len(phases) > 1):
                            schedules = self._calibrate_spsa(
                                maxiter, initial, savefile=save_calibration, session=session
                            )
                        result = self._run_spsa(
                            initial, bounds, phases, schedules, spsa_callback, record_settings=runtime
                        )

                    if zne_last:
                        self._measure_final_zne(session, result.x, start_iter + maxiter - 1, savefile)
            except OptimizationStop:
                result = self._stopped_result(initial)
            finally:
                self._scipy_evaluations = None
                if self._iter_count:
                    print()

            results.append(result)
            if self._stop_requested:
                break

        return results, self.history
