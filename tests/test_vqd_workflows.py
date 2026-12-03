"""Regression coverage for optimizer selection, histories and interrupted runs."""
from importlib import import_module
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_experiments.data_processing.mitigation import LocalReadoutMitigator
from qiskit_experiments.framework import AnalysisResult, ExperimentData
from qiskit_ibm_runtime import EstimatorOptions, EstimatorV2, SamplerOptions, SamplerV2
from qiskit_optimization.utils import algorithm_globals

from FQHE import VQD, fqhe_gard_torus
from FQHE.Ansatz.ansatz_utils import A_gate
from FQHE.Ansatz.warm_starts_ import build_seeded_l6, componer_warm_starts


@pytest.fixture
def model():
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.append(A_gate([0, Parameter("theta")]), [0, 1])
    return qc, SparsePauliOp.from_list([("IZ", 0.5), ("ZI", -0.5)])


@pytest.fixture
def statevector(model):
    def make(**kwargs):
        return VQD(*model, StatevectorEstimator(), StatevectorSampler(seed=42019), **kwargs)
    return make


@pytest.fixture
def runtime(model):
    backend = AerSimulator(method="statevector", max_parallel_threads=1)
    manager = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=42019)
    simulation = {"seed_simulator": 42019}
    return VQD(
        *model, EstimatorV2, SamplerV2, backend=backend, transpiler=manager,
        estimator_options=EstimatorOptions(default_shots=64, simulator=simulation),
        sampler_options=SamplerOptions(default_shots=64, simulator=simulation),
    )


@pytest.fixture
def schedule():
    return {"learning_rate": np.full(3, 0.1), "perturbation": np.full(3, 0.2)}


def test_cobyla_reports_matching_energy(statevector, model, capsys):
    solver = statevector()
    results, (trace,) = solver.run(params=[[0.3]], method="cobyla", maxiter=10)
    printed = capsys.readouterr().out
    assert "COBYLA Iter 1/10 [####------------------------------------] 10% Cost:" in printed
    assert "diff:" in printed and "Energy:" in printed and "SPSA Iter" not in printed
    assert results[0].nfev == 10 and len(trace.fun) < results[0].nfev
    qc, hamiltonian = model
    direct = [Statevector(qc.assign_parameters(x)).expectation_value(hamiltonian).real for x in trace.x]
    np.testing.assert_allclose(trace.energy, direct, atol=1e-12, rtol=0)
    np.testing.assert_allclose(trace.energy, trace.fun, atol=1e-12, rtol=0)


def test_refinement_forms(statevector):
    assert len(statevector().run(maxiter=8)[0]) == 1
    implicit, _ = statevector().run(params=[[0.3]], maxiter=10)
    explicit, _ = statevector().run(params=[[0.3]], refine=True, maxiter=10)
    np.testing.assert_array_equal(implicit[0].x, explicit[0].x)
    results, _ = statevector(k=2).run(params=np.array([[0.3], [0.8]]), refine=True, maxiter=10)
    assert len(results) == 2


def test_reused_states_keep_original_deflation_weights(statevector, model):
    solver = statevector(k=3, betas=[2.5, 7.5])
    results, traces = solver.run(
        params=[[0.3], [1.1], [0.65]], refine=[True, False, True], use_previous=True, maxiter=10,
    )
    qc, hamiltonian = model
    a, b, last = [Statevector(qc.assign_parameters(result.x)) for result in results]
    penalty = 2.5 * abs(np.vdot(a.data, last.data))**2 + 7.5 * abs(np.vdot(b.data, last.data))**2
    assert results[2].fun == pytest.approx(last.expectation_value(hamiltonian).real + penalty, abs=1e-12)
    np.testing.assert_array_equal(results[1].x, [1.1])
    assert not traces[1].x


def test_checkpoint_is_scoped_to_run(statevector, tmp_path):
    solver = statevector()
    path = tmp_path / "checkpoint.pkl"
    options = {"disp": False}
    solver.run(params=[[0.3]], maxiter=8, savefile=path, minimizer_options=options)
    initial = path.read_bytes()
    solver.run(params=[[0.7]], maxiter=8, minimizer_options=options)
    assert path.read_bytes() == initial
    assert options == {"disp": False}


def test_stop_preserves_preceding_results(statevector, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    solver = statevector(k=2)
    callback = solver.callback

    def stop_after_first(intermediate_result):
        if solver._step == 1:
            (tmp_path / "STOP").touch()
        callback(intermediate_result)

    monkeypatch.setattr(solver, "callback", stop_after_first)
    results, traces = solver.run(params=[[0.3], [1.1]], maxiter=10)
    assert len(results) == len(traces) == 2
    assert results[1].success is False and results[1].fun == traces[1].fun[0]
    assert not (tmp_path / "STOP").exists()


@pytest.mark.parametrize("method", ["COBYLA", "SPSA"])
def test_runtime_stop(runtime, schedule, monkeypatch, tmp_path, method):
    monkeypatch.chdir(tmp_path)
    cost = runtime.cost

    def request_stop_after_evaluation(parameters):
        value = cost(parameters)
        (tmp_path / "STOP").touch()
        return value

    monkeypatch.setattr(runtime, "cost", request_stop_after_evaluation)
    options = {"spsa_settings": schedule} if method == "SPSA" else {}
    budget = 3 if method == "SPSA" else 10
    results, traces = runtime.run(params=[[0.3]], method=method, maxiter=budget, **options)
    assert len(results) == len(traces) == 1
    assert results[0].success is False
    assert not (tmp_path / "STOP").exists()


def test_runtime_validation_precedes_session(runtime, monkeypatch):
    module = import_module("FQHE.solvers.VQD")

    def unexpected_session(**kwargs):
        pytest.fail("No session should open for invalid input")

    monkeypatch.setattr(module, "Session", unexpected_session)
    with pytest.raises(ValueError, match="requires calibrate_spsa"):
        runtime.run(method="SPSA", maxiter=3)
    with pytest.raises(ValueError, match="requires plain Runtime SPSA and a savefile"):
        runtime.run(method="SPSA", maxiter=3, zne_last=True)
    with pytest.raises(ValueError, match="must supply at least"):
        runtime.run(method="SPSA", maxiter=3,
                    spsa_settings={"learning_rate": [0.1], "perturbation": [0.2]})


def test_lowercase_spsa_and_termination_diagnostics(statevector, schedule, capsys):
    algorithm_globals.random_seed = 42019
    solver = statevector()
    _, (trace,) = solver.run(params=[[0.3]], method="spsa", maxiter=3,
                              spsa_settings=schedule, spsa_callback="termination", trust_region=1)
    assert all(record["cost_source"] == "perturbation_mean" for record in trace.opt_results)
    assert trace.energy == trace.K_outside == [None] * 3
    assert "Perturbation mean" in capsys.readouterr().out


@pytest.mark.parametrize(("q", "expected"), [(0, 3), (1, 5), (2, 1)])
def test_ri_gard_root_selects_momentum_penalty(q, expected):
    root = fqhe_gard_torus(N=6, blocks=3, init_q=q, time_reversal=True)
    solver = VQD(root, SparsePauliOp("I" * 6), StatevectorEstimator(),
                 StatevectorSampler(default_shots=1024, seed=42019))
    assert solver.K_objetive == expected
    assert solver.sample_K(np.zeros(root.num_parameters)) == 0

    start = np.full(root.num_parameters, 0.4)
    schedule = {"learning_rate": [0.05], "perturbation": [0.1]}
    results, (trace,) = solver.run(
        params=[start], method="SPSA", maxiter=1, spsa_settings=schedule, K_weight=0.5,
    )
    assert trace.K_outside[0] > 0
    assert results[0].fun == pytest.approx(trace.energy[0] + 0.5 * trace.K_outside[0])


def test_composite_momentum_uses_leading_root_with_optional_override():
    cell = build_seeded_l6(np.zeros(15))
    composite, seeds = componer_warm_starts([cell, cell])
    args = composite, SparsePauliOp("I" * 12), StatevectorEstimator(), StatevectorSampler(seed=1)
    vector = [seeds[p] for p in composite.parameters]
    solver = VQD(*args)
    results, _ = solver.run(params=[vector], use_previous=True, K_weight=0.5)
    assert len(results) == 1
    assert solver.K_objetive == 5
    assert solver.sample_K(vector) == 1
    assert VQD(*args, target_momentum=10).sample_K(vector) == 0


def test_benchmark_results_are_mapped_by_device_component(model, monkeypatch):
    module = import_module("FQHE.solvers.VQD")
    backend = GenericBackendV2(2, basis_gates=["sx", "x", "cz"],
                               coupling_map=[[0, 1], [1, 0]], seed=42019)
    solver = VQD(*model, EstimatorV2, SamplerV2, backend=backend, do_benchmarking=True)
    data = ExperimentData()
    error = np.array([[0.9, 0.1], [0.1, 0.9]])
    mitigator = LocalReadoutMitigator([error, error], qubits=[0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data.add_analysis_results([
            AnalysisResult("EPG_x", 0.02, device_components=["Q1"]),
            AnalysisResult("EPG_x", 0.03, device_components=["Q0"]),
            AnalysisResult("EPG_cz", 0.04, device_components=["Q1", "Q0"]),
            AnalysisResult("T1", 1.1e-4, device_components=["Q1"]),
            AnalysisResult("Local Readout Mitigator", mitigator),
        ])

    solver.batches_exp = SimpleNamespace(run=lambda **kwargs: data)

    class SamplerStub:
        def __init__(self, mode):
            self.options = SimpleNamespace(environment=SimpleNamespace())

    monkeypatch.setattr(module, "SamplerV2", SamplerStub)
    monkeypatch.setattr(module, "generate_preset_pass_manager", lambda *, target, optimization_level: target)
    calibrated = solver.benchmarking(session=object())
    assert calibrated["x"][(0,)].error == pytest.approx(0.03)
    assert calibrated["x"][(1,)].error == pytest.approx(0.02)
    assert calibrated["x"][(1,)].duration == backend.target["x"][(1,)].duration
    assert calibrated["cz"][(1, 0)].error == pytest.approx(0.04)
    assert calibrated["measure"][(1,)].error == pytest.approx(0.1)
    assert calibrated.qubit_properties[1].t1 == pytest.approx(1.1e-4)


def test_runtime_calibration_restores_primitives(runtime):
    estimator, sampler = runtime.estimator, runtime.sampler
    algorithm_globals.random_seed = 42019
    schedule = runtime.calibrate_spsa(3, np.array([0.3]))
    assert len(schedule["learning_rate"]) == len(schedule["perturbation"]) == 3
    assert runtime.estimator is estimator and runtime.sampler is sampler


def test_runtime_reuse_needs_neither_session_nor_spsa_schedule(runtime, monkeypatch):
    module = import_module("FQHE.solvers.VQD")

    def unexpected_session(**kwargs):
        pytest.fail("No session should open when all states are reused")

    monkeypatch.setattr(module, "Session", unexpected_session)
    results, (trace,) = runtime.run(method="SPSA", params=[[0.3]], use_previous=True)
    np.testing.assert_array_equal(results[0].x, [0.3])
    assert not trace.fun


def test_runtime_zne_output_paths_for_multiple_states(model, runtime, schedule, tmp_path):
    backend = runtime.backend
    solver = VQD(
        *model, EstimatorV2, SamplerV2, backend=backend, transpiler=runtime._transpiler, k=2,
        estimator_options=runtime.estimator_options, sampler_options=runtime.sampler_options,
    )
    algorithm_globals.random_seed = 42019
    with pytest.warns(UserWarning, match="resilience_level option has no effect"):
        results, _ = solver.run(
            params=[[0.3], [0.9]], method="SPSA", maxiter=3, spsa_settings=schedule,
            zne_last=True, savefile=tmp_path / "checkpoint.pkl",
        )
    assert len(results) == 2
    assert {path.name for path in tmp_path.glob("zne_param*.pkl")} == {
        "zne_param_2_state_1.pkl", "zne_param_2_state_2.pkl",
    }


def test_pass_manager_reapplies_layout_to_logical_operator(model, statevector):
    solver = statevector()
    for qubits in (3, 2):
        backend = GenericBackendV2(qubits, seed=42019)
        manager = generate_preset_pass_manager(
            backend=backend, optimization_level=3, initial_layout=[1, 0], seed_transpiler=42019,
        )
        solver._apply_pass_manager(manager)
        assert solver._hamiltonian.num_qubits == qubits
        assert solver._hamiltonian == model[1].apply_layout(solver._ansatz.layout)
