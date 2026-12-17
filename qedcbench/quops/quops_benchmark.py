"""QUOPS Benchmark - command-line driver for the Qiskit and CUDA-Q kernels.

    python quops/quops_benchmark.py                    # Qiskit Aer, qedclib's default noise model (QV 2048)
    python quops/quops_benchmark.py --noise quops      # QUOPS depolarizing model (p1=0.002, p2=0.05; Q = 36, as in PRAQTICE)
    python quops/quops_benchmark.py -a cudaq --noise quops   # CUDA-Q on the GPU (nvidia), QUOPS model
    python quops/quops_benchmark.py --nonoise          # noiseless (every shape passes)
    python quops/quops_benchmark.py -a cudaq -b density-matrix-cpu --noise quops   # CUDA-Q, exact noise on the CPU
    python quops/quops_benchmark.py -a cudaq -n 30 -d 15 -c 2 --num_mirrors 1 --nonoise   # one 30-qubit shape
    python quops/quops_benchmark.py --probe -min 6 -max 12   # probe: 3 shapes per width, 6 circuits each; estimates the boundary
    python quops/quops_benchmark.py -min 12 -max 24 --size_step 0.1   # larger widths: sizes at least 10% apart at each width

The run is saved to __data/<backend_id>/QUOPS-results.json and the plots to
__images/<backend_id>/QUOPS-*.jpg and .pdf, in the current directory. To remake the
plots from the saved data: quops_benchmark.plot_results(backend_id).

The API kernels are qiskit_kernel/quops_kernel.py and cudaq_kernel/quops_kernel.py
(same file name, same functions); shared code is in _common/quops_fctns.py.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

try:
    import pandas as pd
except ImportError:
    raise ImportError("QUOPS needs pandas, which is not part of the base install: pip install pandas") from None

import qedclib
from qedclib import metrics

QUOPS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(QUOPS_DIR, "_common"))  # quops_fctns.py

from quops_fctns import (
    CX, adjoint_arrays, rc_rewrite_arrays, sample_quops_arrays, shape_size,
    clifford_layer_arrays, sample_mcfe_cap_indices, effective_polarization_from_counts,
    ShapePolarizationData, enumerate_shapes, default_shape_schedule, _is_at_least,
    pass_statistics, in_utility_cone, quops_score_from_summary,
    omega_simulated, omega_projected, error_mitigation_overhead,
    BenchmarkResult, GateDurations,
    QUOPS_THRESHOLD, DEFAULT_FAMILYWISE_ALPHA,
)

# QUOPS depolarizing noise (noise="quops"), as in the PRAQTICE notebooks (validated at Q = 36)
P_1Q, P_2Q = 0.002, 0.05

# Default backend (a qedclib backend id): Qiskit runs Aer; CUDA-Q uses the GPU (with noise it
# simulates trajectories; -b density-matrix-cpu gives exact noise on the CPU)
DEFAULT_BACKEND = {"qiskit": "qasm_simulator", "cudaq": "nvidia"}

# The REF circuits are short Clifford layers that return their target outcome on any working
# device; a mean REF polarization at or below this means near-random outcomes (random gives about 0),
# so the device or the qubits used are suspect and the scan stops
REF_SUSPECT = 0.25


def import_kernel(api):
    """Load <api>_kernel/quops_kernel.py under the unique module name quops_kernel_<api>.

    Both kernels have the same file name, so a plain ``import quops_kernel`` would
    return whichever was loaded first if one session switches APIs.
    """
    name = f"quops_kernel_{api}"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(QUOPS_DIR, f"{api}_kernel", "quops_kernel.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses in the kernel look up their module here
    spec.loader.exec_module(module)
    return module


def load_kernel(api, backend_id):
    """Import the kernel module for this API and return it with a backend label for plots."""
    if api == "qiskit":
        kernel = import_kernel("qiskit")
        import qiskit, qiskit_aer
        if str(backend_id).endswith("simulator"):
            backend_label = f"Qiskit Aer {qiskit_aer.__version__} (Qiskit {qiskit.__version__})"
        else:
            # a device or an IBM fake backend: name it (fake backends simulate on Aer)
            backend_label = f"{backend_id} (Qiskit {qiskit.__version__})"

    elif api == "cudaq":
        import cudaq
        cudaq.set_target(backend_id)
        kernel = import_kernel("cudaq")
        # e.g. "amd64-cu12-0.16.0" (drops the GitHub URL and commit hash)
        version = cudaq.__version__.split(" (")[0].removeprefix("CUDA-Q Version ")
        backend_label = f"CUDA-Q {version} ({cudaq.get_target().name})"

    else:
        raise ValueError(f"Unknown API '{api}': use qiskit or cudaq")

    return kernel, backend_label


############### Save and Load Data

def data_file(backend_id):
    """Path of the saved QUOPS data for a backend: __data/<backend_id>/QUOPS-results.json."""
    return os.path.join(os.getcwd(), "__data", backend_id.replace("/", "_"), "QUOPS-results.json")


def _json_value(value):
    """Convert numpy scalars (np.int64, np.bool_, ...) for json.dump."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot save {type(value).__name__} as JSON")


def save_data(result, run_info, quiet=False):
    """Save a QUOPS run to __data/<backend_id>/QUOPS-results.json.

    The file holds ``run_info`` (backend, API, settings, start and end time), the score
    (Q, its shape, Omega, significance used), the summary table (one row per shape tested)
    and the raw BR/RR/REF polarizations per shape. ``plot_results`` draws the plots from it,
    so they can be remade later without running the benchmark again.
    ``run()`` also saves after each shape (``"finished": false``, ``quiet=True``), so a run that
    hangs or dies keeps the shapes it finished.
    """
    data = dict(run_info)
    data.update(
        quops=result.quops,
        shape=result.shape,
        omega=result.omega,
        omega_note=result.omega_note,
        conditional_quops=result.conditional_quops,
        conditional_shape=result.conditional_shape,
        conditional_overhead=result.conditional_overhead,
        consumed_significance=result.consumed_significance,
        summary=result.summary.to_dict(orient="records"),
        shape_data=[asdict(shape) for shape in result.shape_data],
    )
    path = data_file(run_info["backend_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_value)
    if not quiet:
        print(f"... saved {path}")


def probe_file(backend_id):
    """Path of the saved QUOPS probe for a backend: __data/<backend_id>/QUOPS-probe.json."""
    return os.path.join(os.getcwd(), "__data", backend_id.replace("/", "_"), "QUOPS-probe.json")


def save_probe(rows, estimates, best, run_info, quiet=False):
    """Save a probe to __data/<backend_id>/QUOPS-probe.json.

    The file holds ``run_info`` (backend, API, settings, start and end time), the shapes probed
    (width, depth, size, lambda, lower bound), the estimate per width and the best one.
    ``run_probe()`` also saves after each shape (``"finished": false``, no estimates yet).
    """
    data = dict(run_info)
    data.update(shapes=list(rows), estimates=list(estimates), best=best)
    path = probe_file(run_info["backend_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_value)
    if not quiet:
        print(f"... saved {path}")


def load_data(backend_id):
    """Load a run saved by ``save_data``. Returns ``(result, run_info)``: the BenchmarkResult
    and a dict with everything else in the file (backend, API, settings, times)."""
    with open(data_file(backend_id)) as f:
        data = json.load(f)

    def as_shape(value):
        return tuple(value) if value is not None else None

    result = BenchmarkResult(
        summary=pd.DataFrame(data.pop("summary")),
        quops=data.pop("quops"),
        shape=as_shape(data.pop("shape")),
        omega=data.pop("omega"),
        omega_note=data.pop("omega_note"),
        conditional_quops=data.pop("conditional_quops"),
        conditional_shape=as_shape(data.pop("conditional_shape")),
        conditional_overhead=data.pop("conditional_overhead"),
        consumed_significance=data.pop("consumed_significance"),
        shape_data=[
            ShapePolarizationData(
                width=shape["width"], size=shape["size"], depth=shape["depth"], zeta=shape["zeta"],
                br=tuple(tuple(mirrors) for mirrors in shape["br"]),
                rr=tuple(tuple(mirrors) for mirrors in shape["rr"]),
                ref=tuple(shape["ref"]), metadata=shape["metadata"],
            )
            for shape in data.pop("shape_data")
        ],
    )
    return result, data


############### Plot Results

def plot_results(backend_id=None, api="qiskit"):
    """Plot a saved QUOPS run: read __data/<backend_id>/QUOPS-results.json and save the
    shape-scan and polarization plots as .jpg and .pdf under __images/<backend_id>/.

    Args:
        backend_id: the backend the run was saved under (default: the API's default backend)
        api: used only to pick the default backend_id (default "qiskit")
    """
    from quops_fctns import plot_quops_scan

    if backend_id is None:
        backend_id = DEFAULT_BACKEND.get(api, "")
    result, run_info = load_data(backend_id)

    # the date of the run, not of the plot
    run_date = datetime.datetime.fromisoformat(run_info["start_time"])
    folder = os.path.join(os.getcwd(), "__images", backend_id.replace("/", "_"))

    # A run whose shapes all have lambda = NaN (e.g. the REF circuits' mean polarization was not
    # positive, so the estimate is undefined) has nothing to plot. Say so instead of failing, and
    # remove plots left from an earlier run so they aren't shown with this one.
    polarization = pd.to_numeric(result.summary.get("mean_polarization", pd.Series(dtype=float)), errors="coerce")
    if not np.isfinite(polarization).any():
        for name in ("QUOPS-shape-scan", "QUOPS-polarization"):
            for ext in ("jpg", "pdf"):
                path = os.path.join(folder, f"{name}.{ext}")
                if os.path.exists(path):
                    os.remove(path)
        print("... no plots: no shape has a polarization (lambda is NaN for every shape tested)")
        return

    label = f"Backend: {run_info['backend_label']} | {run_date.day} {run_date:%B %Y}\n{run_info['settings_label']}"
    figures = plot_quops_scan(
        result.summary,
        title=f"QUOPS Benchmark  (Q = {result.quops})",
        label=label,
    )

    os.makedirs(folder, exist_ok=True)
    for figure, name in zip(figures, ("QUOPS-shape-scan", "QUOPS-polarization")):
        for ext in ("jpg", "pdf"):
            path = os.path.join(folder, f"{name}.{ext}")
            # tight keeps the legend, which sits outside the axes
            figure.savefig(path, bbox_inches="tight")
            print(f"... saved {path}")


############### Gate-array helpers (API-neutral)

def _frozen_arrays(gates, q0s, q1s, angles, phis=None, lams=None):
    """Return ``(gates, q0s, q1s, angles, phis, lams)`` as plain int/float lists."""
    n = len(gates)
    return (
        [int(gate) for gate in gates],
        [int(qubit) for qubit in q0s],
        [int(qubit) for qubit in q1s],
        [float(angle) for angle in angles],
        [0.0] * n if phis is None else [float(value) for value in phis],
        [0.0] * n if lams is None else [float(value) for value in lams],
    )


@dataclass(frozen=True)
class MCFECapArrays:
    """MCFE caps as gate arrays: L, L' = P L^dag, and the target bit string."""

    initial: tuple
    final: tuple
    target: str


def sample_mcfe_cap_arrays(width: int, seed=None) -> MCFECapArrays:
    """Array version of PRAQTICE's ``sample_mcfe_caps`` (same seed gives the same caps)."""
    cliffords, paulis, final, target = sample_mcfe_cap_indices(width, seed)
    initial_arrays = clifford_layer_arrays(cliffords)
    final_arrays = clifford_layer_arrays(final)
    return MCFECapArrays(
        initial=_frozen_arrays(*initial_arrays[:6]),
        final=_frozen_arrays(*final_arrays[:6]),
        target=target,
    )


def _rc_arrays(arrays, width, seed, style):
    """Randomized compilation of a gate-array circuit (PRAQTICE's ``randomized_compilation``)."""
    gates, q0s, q1s, angles, phis, lams = arrays
    return _frozen_arrays(*rc_rewrite_arrays(gates, q0s, q1s, angles, width, phis, lams,
                                             seed=seed, style=style))


############### Scan loop (API-neutral; moved from the kernels, ALIGNMENT-LOG entry 6)
#
# For each shape the scan creates the circuits (get_circuits), runs them (run_circuits),
# and turns the counts into polarizations (estimate_shape_polarization); ALIGNMENT-LOG
# entries 9-10. The functions take ``api`` and load that kernel module, which supplies only:
#   build_mirror(kind, width, parts, compile_once) -> a runnable BR/RR/REF circuit, where
#       parts are gate-array tuples (gates, q0s, q1s, angles, phis, lams) in execution order
#   make_depolarizing_noise(p_1q, p_2q) and the device noise models
# The circuits run through qedclib's execute module (run_circuits, ALIGNMENT-LOG entry 15).
# The kernels' sample_counts is still used by collect_reference_ensemble and the tutorials.


def collect_reference_ensemble(
    api,
    width: int,
    *,
    num_mirrors: int = 8,
    shots: int = 1000,
    noise_model=None,
    seed=None,
    compile_once: bool = True,
) -> tuple[float, ...]:
    """Collect the width-w M3 (SPAM reference) ensemble L' L."""
    kernel = import_kernel(api)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(int(num_mirrors)):
        caps = sample_mcfe_cap_arrays(width, seed=int(rng.integers(0, 2**31 - 1)))
        ref_circuit = kernel.build_mirror("ref", width, (caps.initial, caps.final), compile_once=compile_once)
        counts = kernel.sample_counts(ref_circuit, shots=shots, noise_model=noise_model)
        samples.append(effective_polarization_from_counts(counts, width, target=caps.target))
    return tuple(samples)


############### Get Circuits

def get_circuits(
    num_qubits: int,
    depth: int,
    zeta: float = 1.0,
    max_circuits: int = 10,
    num_mirrors: int = 4,
    rc_style: str = "pauli_frame",
    seed=None,
    reference: Sequence[float] | None = None,
    compile_once: bool = True,
    api: str = "qiskit",
):
    """Create the BR, RR and REF mirror circuits for one circuit shape (width, depth).

    The scan calls this once per shape, so it can stop as soon as a shape fails.

    Args:
        num_qubits: circuit width w
        depth: circuit depth d (layer pairs)
        zeta: fraction of qubits in the final layer (default 1.0)
        max_circuits: random circuits for this shape (default 10)
        num_mirrors: mirror samples per circuit (default 4)
        rc_style: randomized-compilation style (default "pauli_frame")
        seed: random seed for this shape (default None)
        reference: SPAM reference polarizations to use instead of REF circuits; with it,
            no REF circuits are built (default None)
        compile_once: CUDA-Q only, passed to the kernel's ``build_mirror`` (ALIGNMENT-LOG
            entry 2); same seed, same circuits either way (default True)
        api: "qiskit" (default) or "cudaq"

    As in PRAQTICE's ``run_quops``, each mirror sample draws independent MCFE caps
    for BR, RR and REF, and gets its own REF circuit (ALIGNMENT-LOG entry 1).

    Returns ``(all_qcs, shape_info)``: ``all_qcs`` is ``{str(num_qubits): {circuit_id: circuit}}``
    with ids like ``"c3_m1_br"`` (circuit 3, mirror 1), in run order; ``shape_info`` holds
    ``targets`` (the target bit string for each id), the shape's size and gate counts.
    """
    if int(max_circuits) < 1:
        raise ValueError("max_circuits must be at least one")

    kernel = import_kernel(api)
    width = int(num_qubits)
    num_circuits = int(max_circuits)
    rng = np.random.default_rng(seed)
    circuits, targets = {}, {}

    size = shape_size(width, depth, zeta)
    one_qubit = two_qubit = 0
    reference_sizes = []

    for c in range(num_circuits):
        gates, q0, q1, angles, size = sample_quops_arrays(
            width, depth, zeta, seed=int(rng.integers(0, 2**31 - 1))
        )
        two_qubit = sum(1 for gate in gates if gate == CX)
        one_qubit = len(gates) - two_qubit
        circuit = _frozen_arrays(gates, q0, q1, angles)
        inverse = _frozen_arrays(*adjoint_arrays(*circuit))

        for m in range(int(num_mirrors)):
            caps_br, caps_rr, caps_ref = (
                sample_mcfe_cap_arrays(width, seed=int(cap_seed))
                for cap_seed in rng.integers(0, 2**31 - 1, size=3)
            )
            seeds = rng.integers(0, 2**31 - 1, size=3)
            br_inverse = _rc_arrays(inverse, width, int(seeds[0]), rc_style)
            rr_forward = _rc_arrays(circuit, width, int(seeds[1]), rc_style)
            rr_inverse = _rc_arrays(inverse, width, int(seeds[2]), rc_style)

            reference_sizes.append(len(rr_forward[0]))

            circuit_id = f"c{c}_m{m}"
            circuits[f"{circuit_id}_br"] = kernel.build_mirror(
                "br", width, (caps_br.initial, circuit, br_inverse, caps_br.final), compile_once=compile_once)
            targets[f"{circuit_id}_br"] = caps_br.target
            circuits[f"{circuit_id}_rr"] = kernel.build_mirror(
                "rr", width, (caps_rr.initial, rr_forward, rr_inverse, caps_rr.final), compile_once=compile_once)
            targets[f"{circuit_id}_rr"] = caps_rr.target
            if reference is None:
                circuits[f"{circuit_id}_ref"] = kernel.build_mirror(
                    "ref", width, (caps_ref.initial, caps_ref.final), compile_once=compile_once)
                targets[f"{circuit_id}_ref"] = caps_ref.target

    shape_info = {
        "targets": targets,
        "size": size,
        "one_qubit_gates": one_qubit,
        "two_qubit_gates": two_qubit,
        "median_reference_size": float(np.median(reference_sizes)) if reference_sizes else float("nan"),
    }
    return {str(width): circuits}, shape_info


############### Run Circuits

def is_simulator(api, backend_id):
    """True for local simulators (Qiskit *simulator ids, every CUDA-Q target QUOPS runs);
    False for hardware and IBM fake backends."""
    return api == "cudaq" or str(backend_id).endswith("simulator")


def check_transpiled_two_qubit_gates(all_qcs):
    """On a Qiskit device backend (not a simulator), transpile the shape's first BR circuit the
    way qedclib will and compare its two-qubit gate count with the circuit's own. Routing can only
    add gates; fewer means the transpiler cancelled part of the mirror, so warn."""
    ex = qedclib.execute
    backend = getattr(ex, "backend", None)
    name = str(getattr(backend, "name", ""))
    if backend is None or name.endswith("simulator"):
        return
    from qiskit import transpile
    qc = next(qc for circuits in all_qcs.values() for circuit_id, qc in circuits.items()
              if circuit_id.endswith("_br"))
    options = getattr(ex, "backend_exec_options", None) or {}
    transpiled = transpile(qc, backend, optimization_level=options.get("optimization_level"),
                           layout_method=options.get("layout_method"),
                           routing_method=options.get("routing_method"), seed_transpiler=0)

    def two_qubit_count(circuit):
        return sum(1 for item in circuit.data
                   if item.operation.num_qubits == 2 and item.operation.name not in ("barrier", "measure"))

    logical, physical = two_qubit_count(qc), two_qubit_count(transpiled)
    note = "" if physical >= logical else "  WARNING: fewer than the circuit has; the transpiler cancelled gates"
    print(f"  {qc.name or 'BR circuit'}: two-qubit gates {logical} -> {physical} after transpiling "
          f"for {name} (routing adds {max(0, physical - logical)}){note}")


def physical_qubits_used():
    """Physical qubits used by the circuits of qedclib's last execute call (Qiskit), from their
    transpiled layouts, as a sorted list; None when not known (CUDA-Q, or a circuit has no layout)."""
    circuits = getattr(qedclib.execute, "last_transpiled_circuits", None)
    if not circuits:
        return None
    qubits = set()
    for qc in circuits:
        layout = getattr(qc, "layout", None)
        if layout is None:
            return None
        qubits.update(int(q) for q in layout.final_index_layout())
    return sorted(qubits)


def run_circuits(all_qcs, num_shots: int = 1000, api: str = "qiskit"):
    """Execute the circuits from ``get_circuits`` through qedclib, in one ``submit_circuits`` call.

    The backend and noise model are set once per run by ``run()`` (``ex.set_execution_target``).
    qedclib transpiles the circuits for the backend and records each circuit's execution time
    and job id in its metrics.

    Args:
        all_qcs: circuit dict from get_circuits()
        num_shots: shots per circuit (default 1000)
        api: "qiskit" (default) or "cudaq"

    Returns ``(counts, tau_wall)``: counts by circuit id, keyed q0-first, and the execution
    time qedclib records for the BR and RR circuits (REF is excluded from tau_wall, as in PRAQTICE).
    Returns ``(None, 0.0)`` if the run was stopped (``ex.request_cancel()``) before every
    circuit returned counts.
    """
    ex = qedclib.execute
    counts = {}
    if api == "qiskit":
        check_transpiled_two_qubit_gates(all_qcs)

    # result handler, called by qedclib for each circuit
    def collect_counts(qc, result, group, circuit_id, shots):
        circuit_counts = result.get_counts()
        if api == "qiskit":
            # Qiskit keys are little-endian (q0 rightmost); reverse to q0-first, as CUDA-Q returns them
            counts[circuit_id] = {key[::-1]: value for key, value in circuit_counts.items()}
        else:
            counts[circuit_id] = {key: value for key, value in circuit_counts.items()}

    ex.init_execution(collect_counts)
    ex.submit_circuits(all_qcs, num_shots=num_shots)

    num_circuits = sum(len(circuits) for circuits in all_qcs.values())
    if len(counts) != num_circuits and getattr(ex, "cancel_requested", False):
        return None, 0.0
    if len(counts) != num_circuits:
        raise RuntimeError(f"QUOPS: only {len(counts)} of {num_circuits} circuits returned counts")

    tau_wall = 0.0
    for group, circuits in all_qcs.items():
        for circuit_id in circuits:
            if not circuit_id.endswith("_ref"):
                tau_wall += metrics.get_metric(str(group), circuit_id, "exec_time") or 0.0
    return counts, tau_wall


def estimate_shape_polarization(
    api,
    width: int,
    depth: int,
    zeta: float,
    *,
    num_circuits: int = 10,
    num_mirrors: int = 4,
    shots: int = 1000,
    rc_style: str = "pauli_frame",
    seed=None,
    reference: Sequence[float] | None = None,
    reference_mirrors: int = 8,
    compile_once: bool = True,
) -> ShapePolarizationData:
    """Collect the M1/M2/M3 mirror data for one circuit shape.

    Creates the shape's circuits (``get_circuits``), runs them (``run_circuits``),
    and turns the counts into polarizations.
    A supplied ``reference`` is used instead of the per-mirror REF measurements.
    Returns None if the run was stopped before the shape finished.
    """
    all_qcs, shape_info = get_circuits(
        width, depth, zeta,
        max_circuits=num_circuits, num_mirrors=num_mirrors, rc_style=rc_style,
        seed=seed, reference=reference, compile_once=compile_once, api=api,
    )
    counts, tau_wall = run_circuits(all_qcs, num_shots=shots, api=api)
    if counts is None:
        return None  # run stopped
    # qedclib's last_exec_time is the execution time the backend reported (IBM: execution spans;
    # local Aer: time_taken); 0 when it reported none and exec_time fell back to wall-clock time
    time_reported = getattr(qedclib.execute, "last_exec_time", 0.0) > 0.0
    physical_qubits = physical_qubits_used() if api == "qiskit" else None

    targets = shape_info["targets"]
    polarization = {
        circuit_id: effective_polarization_from_counts(counts[circuit_id], width, target=targets[circuit_id])
        for circuit_id in counts
    }
    circuit_range, mirror_range = range(int(num_circuits)), range(int(num_mirrors))
    br_by_circuit = [tuple(polarization[f"c{c}_m{m}_br"] for m in mirror_range) for c in circuit_range]
    rr_by_circuit = [tuple(polarization[f"c{c}_m{m}_rr"] for m in mirror_range) for c in circuit_range]
    ref_samples = [polarization[f"c{c}_m{m}_ref"] for c in circuit_range for m in mirror_range] \
        if reference is None else []

    size = shape_info["size"]
    one_qubit, two_qubit = shape_info["one_qubit_gates"], shape_info["two_qubit_gates"]
    shots_kept = 2 * int(shots) * len(circuit_range) * len(mirror_range)

    return ShapePolarizationData(
        width=int(width),
        size=int(size),
        depth=int(depth),
        zeta=float(zeta),
        br=tuple(br_by_circuit),
        rr=tuple(rr_by_circuit),
        ref=tuple(reference) if reference is not None else tuple(ref_samples),
        metadata={
            "rc_style": rc_style,
            "shots": int(shots),
            "num_mirrors": int(num_mirrors),
            "one_qubit_gates": one_qubit,
            "two_qubit_gates": two_qubit,
            "median_reference_size": shape_info["median_reference_size"],
            "tau_wall": tau_wall,
            "time_reported": time_reported,
            "physical_qubits": physical_qubits,
            "shots_kept": shots_kept,
            "shots_rejected": 0,
        },
    )


def run_quops_benchmark(
    api,
    shapes: Sequence[dict] | None = None,
    *,
    width_range: Sequence[int] = (2, 6),
    zeta: float | None = None,
    num_circuits: int = 10,
    num_mirrors: int = 4,
    shots: int = 1000,
    rc_style: str = "pauli_frame",
    estimator: str = "eq45",
    threshold: float = QUOPS_THRESHOLD,
    conditional_threshold: float | None = None,
    alpha_per_test: float = DEFAULT_FAMILYWISE_ALPHA,
    familywise_alpha: float = DEFAULT_FAMILYWISE_ALPHA,
    reference_mirrors: int = 8,
    bootstrap_resamples: int = 2000,
    durations: GateDurations | None = None,
    seed=None,
    progress: Callable[[str], None] | None = print,
    compile_once: bool = True,
    should_stop: Callable[[], bool] | None = None,
    on_shape: Callable[[list, list, float], None] | None = None,
) -> BenchmarkResult:
    """Run the formal QUOPS benchmark of Supplementary Section V.

    Shapes are visited in increasing size, and a shape enters the capability
    region when the one-sided ``1 - alpha`` lower bound on its mean
    polarization clears ``threshold``.  A passing test costs no significance
    and a failing one charges ``alpha``; the run ends once the budget is spent.

    With the default ``alpha_per_test = familywise_alpha`` the first failure
    exhausts the budget, giving the single increasing path through shape space
    that Methods requires for ``Q`` to be a 95% confidence estimate.

    To allow N failures, pass ``alpha_per_test = familywise_alpha / N`` (``run(max_failures=N)``).

    ``api`` is "qiskit" or "cudaq" (the kernel is loaded with ``import_kernel``).
    ``compile_once`` is passed to ``estimate_shape_polarization`` (ALIGNMENT-LOG entry 2).
    ``should_stop`` is checked before each shape; when it returns True, or a shape is stopped
    part-way, the scan ends with the shapes finished so far (ALIGNMENT-LOG entry 18).
    ``on_shape(rows, shape_data, consumed_significance)`` is called after each shape, so the
    caller can save the shapes finished so far (ALIGNMENT-LOG entry 21).
    """
    if conditional_threshold is not None and conditional_threshold >= threshold:
        raise ValueError("conditional_threshold must be below the main threshold")

    if shapes is None:
        shapes = enumerate_shapes(width_range, zeta)
    schedule = default_shape_schedule(shapes)

    rng = np.random.default_rng(seed)

    rows: list[dict] = []
    collected: list[ShapePolarizationData] = []
    excluded: list[tuple[int, int]] = []
    conditionally_excluded: list[tuple[int, int]] = []
    beta = 0.0

    for shape in schedule:
        if should_stop is not None and should_stop():
            break
        alpha = min(alpha_per_test, familywise_alpha - beta)
        if alpha <= 1e-12:  # budget spent (tolerance for alpha_per_test = familywise_alpha / N)
            break
        if any(_is_at_least(shape, failed) for failed in conditionally_excluded):
            continue

        width, depth = int(shape["width"]), int(shape["depth"])
        shape_zeta = float(shape.get("zeta", 1.0))

        # REF is now measured per mirror inside estimate_shape_polarization
        # (ALIGNMENT-LOG entry 1); the per-width reference cache is no longer used.
        data = estimate_shape_polarization(
            api,
            width,
            depth,
            shape_zeta,
            num_circuits=num_circuits,
            num_mirrors=num_mirrors,
            shots=shots,
            rc_style=rc_style,
            seed=int(rng.integers(0, 2**31 - 1)),
            compile_once=compile_once,
        )
        if data is None:  # stopped part-way through the shape
            break
        collected.append(data)

        statistics = pass_statistics(
            data,
            estimator=estimator,
            threshold=threshold,
            alpha=alpha,
            resamples=bootstrap_resamples,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        statistics.update(
            {
                "in_utility_cone": in_utility_cone(width, data.size),
                "median_reference_size": data.metadata["median_reference_size"],
                "one_qubit_gates": data.metadata["one_qubit_gates"],
                "two_qubit_gates": data.metadata["two_qubit_gates"],
                "tau_wall": data.metadata["tau_wall"],
                "time_reported": data.metadata["time_reported"],
                # kept here only, not also in the saved shape data
                "physical_qubits": data.metadata.pop("physical_qubits"),
                "reference_mean": float(np.mean(data.ref)) if data.ref else float("nan"),
                "shots_kept": data.metadata["shots_kept"],
            }
        )

        lower = statistics["bootstrap_lower"]
        eligible = not any(_is_at_least(shape, failed) for failed in excluded)
        statistics["passes"] = bool(statistics["passes"]) and eligible

        if statistics["passes"]:
            statistics["passes_conditional"] = True
        else:
            excluded.append((width, data.size))
            rescued = (
                conditional_threshold is not None
                and np.isfinite(lower)
                and lower >= conditional_threshold
            )
            statistics["passes_conditional"] = bool(rescued)
            if not rescued:
                beta += alpha
                conditionally_excluded.append((width, data.size))

        statistics["alpha"] = alpha
        statistics["consumed_significance"] = beta
        rows.append(statistics)

        if progress is not None:
            # Q over the shapes finished so far, so a run that hangs or is stopped still shows it
            quops_so_far, _ = quops_score_from_summary(pd.DataFrame(rows), pass_column="passes")
            progress(
                f"w={width:2d} s={data.size:4d} zeta={shape_zeta:.2f}  "
                f"lambda={statistics['mean_polarization']:.4f} "
                f"lower={statistics['bootstrap_lower']:.4f}  "
                f"{'PASS' if statistics['passes'] else 'FAIL'}  Q so far = {quops_so_far}"
            )
        if on_shape is not None:
            on_shape(rows, collected, beta)

        # REF near random: the device or its qubits are faulty, so further shapes mean nothing
        if data.ref and not float(np.mean(data.ref)) > REF_SUSPECT:
            if progress is not None:
                qubits = statistics["physical_qubits"]
                progress(f"  WARNING: the reference (REF) circuits returned near-random results "
                         f"(mean polarization {float(np.mean(data.ref)):.2f})"
                         + (f" on physical qubits {qubits}" if qubits else "")
                         + ". The device or these qubits may be faulty; the scan stops here.")
            break

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(["width", "size"]).reset_index(drop=True)

    quops, shape_at_q = quops_score_from_summary(summary, pass_column="passes")

    omega = float("nan")
    omega_note = "no passing shape inside the utility cone"
    if shape_at_q is not None and not summary.empty:
        row = summary[
            (summary["width"] == shape_at_q[0]) & (summary["size"] == shape_at_q[1])
        ].iloc[0]
        if durations is None:
            omega = omega_simulated(
                int(row["size"]),
                float(row["mean_polarization"]),
                float(row["tau_wall"]),
                int(row["shots_kept"]),
            )
            omega_note = "simulator wall-clock throughput, not a hardware rate"
        else:
            omega = omega_projected(
                int(row["size"]),
                float(row["mean_polarization"]),
                int(row["one_qubit_gates"]),
                int(row["two_qubit_gates"]),
                int(row["width"]),
                durations,
                int(row["shots_kept"]),
            )
            omega_note = "projected from the supplied gate-duration model"

    conditional_quops, conditional_shape, conditional_overhead = 0, None, float("nan")
    if conditional_threshold is not None and not summary.empty:
        conditional_quops, conditional_shape = quops_score_from_summary(
            summary, pass_column="passes_conditional"
        )
        if conditional_quops > quops:
            conditional_overhead = error_mitigation_overhead(conditional_threshold)
        else:
            conditional_quops, conditional_shape = 0, None

    return BenchmarkResult(
        summary=summary,
        quops=quops,
        shape=shape_at_q,
        omega=omega,
        omega_note=omega_note,
        conditional_quops=conditional_quops,
        conditional_shape=conditional_shape,
        conditional_overhead=conditional_overhead,
        consumed_significance=beta,
        shape_data=collected,
    )


############### Run

def get_shapes(min_qubits, max_qubits, skip_qubits=1, max_depth=None, size_step=0.0):
    """List the shapes to scan: utility-cone shapes at widths min_qubits..max_qubits
    (every skip_qubits), with depth <= max_depth (None = 3 x width, 0 = no cap).

    size_step thins the depths at each width: 0 (default) keeps every depth; 0.1 keeps a
    shape only if its size is at least 10% above the last shape kept at that width, so the
    number of shapes per width stops growing with the width."""
    widths = range(min_qubits, max_qubits + 1, max(1, skip_qubits))
    shapes = []
    last_size = {}   # size of the last shape kept at each width
    for shape in enumerate_shapes((min_qubits, max_qubits), 1.0):
        width, depth = shape["width"], shape["depth"]
        depth_cap = 3 * width if max_depth is None else max_depth
        if width in widths and (depth_cap == 0 or depth <= depth_cap):
            if size_step > 0 and width in last_size and shape["size"] < last_size[width] * (1 + size_step):
                continue
            last_size[width] = shape["size"]
            shapes.append(shape)
    return shapes


def set_target(api, kernel, backend_id, noise, provider_backend=None, hub=None, group=None,
               project=None, exec_options=None):
    """Set the qedclib backend once per run. noise="quops" or "none" sets "noise_model";
    "default" leaves it to qedclib (or to exec_options). optimization_level is 1 unless given."""
    qedclib.initialize(api)
    options = dict(exec_options or {})
    if noise == "quops":
        options["noise_model"] = kernel.make_depolarizing_noise(p_1q=P_1Q, p_2q=P_2Q)
    elif noise == "none":
        options["noise_model"] = None
    options.setdefault("optimization_level", 1)
    qedclib.execute.set_execution_target(backend_id, provider_backend=provider_backend,
            hub=hub, group=group, project=project, exec_options=options,
            context="QUOPS Benchmark")
    qedclib.execute.cancel_requested = False  # a Stop from an earlier run must not end this one


def run(
    # App args: the shape sweep and sampling
    min_qubits=2, max_qubits=6, skip_qubits=1, max_depth=None, size_step=0.0,
    max_circuits=10, num_mirrors=4, seed=2026, noise="default", max_failures=1,
    # Exec args: API, backend and shots
    api="qiskit", backend_id=None, num_shots=1000,
    provider_backend=None, hub=None, group=None, project=None, exec_options=None,
    # Benchmark args
    compile_once=True, plot_results=True,
    **kwargs,
):
    """Run the QUOPS benchmark and return its BenchmarkResult.

    App args:
        min_qubits, max_qubits: range of circuit widths to scan (default 2-6)
        skip_qubits: step between widths (default 1)
        max_depth: largest depth (layer pairs) to scan at each width; None = 3 x width
            (default), 0 = the whole utility cone. Deeper shapes are left out, never cut short.
        size_step: smallest size increase between the shapes scanned at one width, as a
            fraction (default 0 = every depth; 0.1 = sizes at least 10% apart). Fewer shapes at
            larger widths; Q can then be up to one step below the boundary. Saved with the run.
        max_circuits: random circuits per shape (default 10)
        num_mirrors: mirror samples per circuit (default 4)
        seed: random seed (default 2026)
        noise: "default" (qedclib decides, as for every other benchmark: its default noise
            model on the simulator, or the "noise_model" given in exec_options), "quops" (the
            QUOPS depolarizing model, p1=0.002, p2=0.05, which gives Q = 36 as in PRAQTICE),
            or "none" (noiseless)
        max_failures: failed shapes before the scan stops (default 1, the paper's method);
            each test then uses alpha = 0.05 / max_failures, so the total stays at 5%

    Exec args:
        api: "qiskit" (default) or "cudaq"
        backend_id: qedclib backend id (default qasm_simulator for Qiskit; nvidia for
            CUDA-Q, density-matrix-cpu for exact noise)
        num_shots: shots per circuit (default 1000)
        provider_backend, hub, group, project: passed to qedclib's set_execution_target
        exec_options: qedclib execution options (default None). noise="quops" or "none"
            sets "noise_model"; "optimization_level" is 1 unless given here.

    Benchmark args:
        compile_once: CUDA-Q only; True (default) runs every mirror through one kernel
            compiled once; False builds and compiles a new kernel per circuit, as in
            the PRAQTICE code (same results, about 100x slower). Ignored for Qiskit.
        plot_results: plot the saved data and save the plots under __images/<backend_id>/
            (default True). The data is always saved to __data/<backend_id>/QUOPS-results.json;
            ``plot_results(backend_id)`` remakes the plots from it later.

    Other keyword arguments are ignored, so the same app/exec dicts can be passed to
    several benchmarks.
    """
    if noise not in ("default", "quops", "none"):
        raise ValueError(f"noise must be 'default', 'quops' or 'none', got {noise!r}")
    if int(max_failures) < 1:
        raise ValueError("max_failures must be at least one")
    if backend_id is None:
        backend_id = DEFAULT_BACKEND.get(api, "")

    kernel, backend_label = load_kernel(api, backend_id)
    print(f"QUOPS Benchmark - {backend_label}")

    # circuits run through qedclib: set the backend and noise model once for the whole run
    set_target(api, kernel, backend_id, noise, provider_backend, hub, group, project, exec_options)

    # shapes in the utility cone for the width sweep, capped at max_depth
    if size_step < 0:
        raise ValueError("size_step must be 0 or more")
    shapes = get_shapes(min_qubits, max_qubits, skip_qubits, max_depth, size_step)
    depth_note = "3 x width" if max_depth is None else ("no cap" if max_depth == 0 else max_depth)
    if not shapes:
        raise ValueError(f"No shapes in the utility cone with depth <= {depth_note} "
                         f"for widths {min_qubits}-{max_qubits}; raise max_depth")
    step_note = f", sizes at least {size_step:.0%} apart" if size_step > 0 else ""
    print(f"Scanning up to {len(shapes)} shapes (depth <= {depth_note}{step_note}), "
          f"stopping after {max_failures} failure{'s' if max_failures > 1 else ''}")

    noise_label = {"none": "noiseless", "quops": f"QUOPS noise model (depolarizing p1={P_1Q} p2={P_2Q})",
                   "default": ("noise model from exec_options" if "noise_model" in (exec_options or {})
                               else "QED-C default noise model")}[noise]
    if noise == "default" and getattr(qedclib.execute, "noise", None) is None:
        # qedclib's default sets no noise model on some targets (CUDA-Q's default is noiseless)
        noise_label = "noiseless (no default noise model on this target)"
    if not is_simulator(api, backend_id):
        noise_label = "device noise"  # noise models apply to the simulators only
    settings_label = (f"{noise_label} | "
                      f"K={max_circuits}, M={num_mirrors}, {num_shots} shots | "
                      f"familywise alpha=0.05"
                      + (f", max {max_failures} failures" if max_failures > 1 else "")
                      + (f" | size step {size_step:.0%}" if size_step > 0 else ""))

    start_time = datetime.datetime.now()
    run_info = {
        "benchmark": "QUOPS",
        "api": api,
        "backend_id": backend_id,
        "backend_label": backend_label,
        "start_time": start_time.isoformat(timespec="seconds"),
        "end_time": None,
        "settings": {
            "min_qubits": min_qubits, "max_qubits": max_qubits, "skip_qubits": skip_qubits,
            "max_depth": max_depth, "size_step": size_step, "max_circuits": max_circuits,
            "num_mirrors": num_mirrors, "seed": seed, "noise": noise, "p_1q": P_1Q if noise == "quops" else 0.0,
            "p_2q": P_2Q if noise == "quops" else 0.0, "max_failures": max_failures,
            "num_shots": num_shots, "compile_once": compile_once,
        },
        "settings_label": settings_label,
        "stopped": False,
    }

    def save_unfinished(rows, shape_data, consumed_significance):
        """Save the shapes finished so far, so a run that hangs or dies keeps them."""
        summary = pd.DataFrame(rows).sort_values(["width", "size"]).reset_index(drop=True)
        quops, shape_at_q = quops_score_from_summary(summary, pass_column="passes")
        partial = BenchmarkResult(
            summary=summary, quops=quops, shape=shape_at_q, omega=float("nan"),
            omega_note=f"run not finished ({len(rows)} shapes saved)",
            conditional_quops=0, conditional_shape=None, conditional_overhead=float("nan"),
            consumed_significance=consumed_significance, shape_data=list(shape_data),
        )
        save_data(partial, dict(run_info, end_time=datetime.datetime.now().isoformat(timespec="seconds"),
                                finished=False), quiet=True)

    result = run_quops_benchmark(
        api,
        shapes,
        width_range=(min_qubits, max_qubits),
        zeta=1.0,
        num_circuits=max_circuits,
        num_mirrors=num_mirrors,
        shots=num_shots,
        rc_style="pauli_frame",
        alpha_per_test=DEFAULT_FAMILYWISE_ALPHA / int(max_failures),
        seed=seed,
        compile_once=compile_once,
        should_stop=lambda: getattr(qedclib.execute, "cancel_requested", False),
        on_shape=save_unfinished,
    )
    end_time = datetime.datetime.now()
    stopped = bool(getattr(qedclib.execute, "cancel_requested", False))
    if not is_simulator(api, backend_id):
        # Omega was computed from tau_wall, the BR and RR circuits' exec_time (Eq. 46). On a device
        # that is the QPU execution time the backend reports (IBM: the job's execution spans, split
        # evenly over its circuits); on a fake backend it is the simulator's time, as for the simulators.
        if str(backend_id).startswith("fake_"):
            if np.isfinite(result.omega):
                result.omega_note = "simulator throughput (fake backend), not a hardware rate"
        elif result.shape is not None and np.isfinite(result.omega):
            at_q = result.summary[(result.summary["width"] == result.shape[0])
                                  & (result.summary["size"] == result.shape[1])].iloc[0]
            if bool(at_q.get("time_reported", False)):
                result.omega_note = "QPU execution time reported by the backend (BR and RR circuits)"
            else:
                result.omega, result.omega_note = float("nan"), "the backend reported no execution time"
    print()
    if stopped:
        print(f"... stopped by user after {len(result.summary)} shapes; results so far:")
    print(result)
    print(f"Capability region: {result.capability_region()}")

    save_data(result, dict(run_info, end_time=end_time.isoformat(timespec="seconds"),
                           stopped=stopped, finished=True))

    if plot_results:
        # plot_results (the argument) hides the function of the same name
        globals()["plot_results"](backend_id)

    return result


############### Probe

def run_probe(
    # App args: the widths to probe and the sampling per shape
    min_qubits=6, max_qubits=12, skip_qubits=1, max_depth=None, points_per_width=3,
    max_circuits=2, num_mirrors=1, seed=2026, noise="default",
    # Exec args: API, backend and shots
    api="qiskit", backend_id=None, num_shots=1000,
    provider_backend=None, hub=None, group=None, project=None, exec_options=None,
    # Benchmark args
    compile_once=True,
    **kwargs,
):
    """Estimate where the QUOPS boundary lies, cheaply, before a full scan. Not a Q.

    For each width it runs a few shapes (points_per_width, spread from the smallest to the
    largest size get_shapes allows) with few circuits each (default 2 circuits x 1 mirror =
    6 circuits per shape). It never stops at a failure and makes no pass/fail claim. For each
    width it fits ln(lambda) against size and prints the size where lambda reaches the
    threshold (1/sqrt(e)). A full scan (run()) over the suggested widths gives the real Q.

    Takes the same app/exec arguments as run(), plus points_per_width. Returns a DataFrame
    with one row per shape probed (width, depth, size, lambda, lower bound). The shapes and
    estimates are saved to __data/<backend_id>/QUOPS-probe.json, after each shape and at the
    end (ALIGNMENT-LOG entry 22).
    """
    if noise not in ("default", "quops", "none"):
        raise ValueError(f"noise must be 'default', 'quops' or 'none', got {noise!r}")
    if backend_id is None:
        backend_id = DEFAULT_BACKEND.get(api, "")

    kernel, backend_label = load_kernel(api, backend_id)
    print(f"QUOPS Probe - {backend_label}")
    set_target(api, kernel, backend_id, noise, provider_backend, hub, group, project, exec_options)

    # a few shapes per width, spread over the sizes the scan would visit
    shapes = []
    for width in range(min_qubits, max_qubits + 1, max(1, skip_qubits)):
        width_shapes = default_shape_schedule(get_shapes(width, width, 1, max_depth))
        if not width_shapes:
            continue
        picks = np.unique(np.round(np.linspace(0, len(width_shapes) - 1, max(1, points_per_width))).astype(int))
        shapes.extend(width_shapes[i] for i in picks)
    if not shapes:
        raise ValueError(f"No shapes in the utility cone for widths {min_qubits}-{max_qubits}")
    print(f"Probing {len(shapes)} shapes, {max_circuits * num_mirrors * 3} circuits each "
          f"({len(shapes) * max_circuits * num_mirrors * 3} circuits); an estimate, not a Q")

    run_info = {
        "benchmark": "QUOPS probe",
        "api": api,
        "backend_id": backend_id,
        "backend_label": backend_label,
        "start_time": datetime.datetime.now().isoformat(timespec="seconds"),
        "end_time": None,
        "settings": {
            "min_qubits": min_qubits, "max_qubits": max_qubits, "skip_qubits": skip_qubits,
            "max_depth": max_depth, "points_per_width": points_per_width,
            "max_circuits": max_circuits, "num_mirrors": num_mirrors, "seed": seed,
            "noise": noise, "num_shots": num_shots, "compile_once": compile_once,
        },
        "threshold": QUOPS_THRESHOLD,
        "num_shapes": len(shapes),
        "stopped": False,
    }

    rng = np.random.default_rng(seed)
    rows = []
    for shape in shapes:
        if getattr(qedclib.execute, "cancel_requested", False):
            print("... stopped by user")
            break
        width, depth = int(shape["width"]), int(shape["depth"])
        data = estimate_shape_polarization(
            api, width, depth, float(shape.get("zeta", 1.0)),
            num_circuits=max_circuits, num_mirrors=num_mirrors, shots=num_shots,
            seed=int(rng.integers(0, 2**31 - 1)), compile_once=compile_once,
        )
        if data is None:
            print("... stopped by user")
            break
        statistics = pass_statistics(data, threshold=QUOPS_THRESHOLD, alpha=DEFAULT_FAMILYWISE_ALPHA,
                                     seed=int(rng.integers(0, 2**31 - 1)))
        rows.append({"width": width, "depth": depth, "size": data.size,
                     "lambda": statistics["mean_polarization"], "lower": statistics["bootstrap_lower"]})
        print(f"w={width:2d} s={data.size:5d}  lambda={rows[-1]['lambda']:.4f} lower={rows[-1]['lower']:.4f}")
        save_probe(rows, [], None, dict(run_info, end_time=datetime.datetime.now().isoformat(timespec="seconds"),
                                        finished=False), quiet=True)
    stopped = bool(getattr(qedclib.execute, "cancel_requested", False))
    probe = pd.DataFrame(rows, columns=["width", "depth", "size", "lambda", "lower"])

    # per width: fit ln(lambda) = a + b * size and solve for lambda = threshold
    print(f"\nEstimated size where lambda = {QUOPS_THRESHOLD:.4f}, per width:")
    best = None
    estimates = []   # one per width, saved with the probe
    for width, group_rows in probe.groupby("width"):
        points = group_rows[group_rows["lambda"] > 0]
        sizes = list(group_rows["size"])
        estimate = {"width": int(width), "size_min": int(sizes[0]), "size_max": int(sizes[-1]),
                    "size_estimate": None}
        estimates.append(estimate)
        if len(points) < 2:
            estimate["note"] = "not enough points to fit"
            print(f"w={width:2d}  not enough points to fit")
            continue
        slope, intercept = np.polyfit(points["size"], np.log(points["lambda"]), 1)
        if slope >= 0:
            estimate["note"] = "lambda does not fall with size here"
            print(f"w={width:2d}  lambda does not fall with size here (sizes {sizes[0]}-{sizes[-1]})")
            continue
        crossing = (np.log(QUOPS_THRESHOLD) - intercept) / slope
        where = "beyond the largest size probed" if crossing > sizes[-1] else (
                "below the smallest size probed" if crossing < sizes[0] else "inside the sizes probed")
        estimate.update(size_estimate=float(crossing), note=where)
        print(f"w={width:2d}  s ~ {crossing:7.0f}  ({where}: {sizes[0]}-{sizes[-1]})")
        if sizes[0] <= crossing <= sizes[-1] and (best is None or crossing > best[1]):
            best = (int(width), float(crossing))
    if best is not None:
        print(f"\nLargest crossing inside a width's sizes: w={best[0]}, s ~ {best[1]:.0f}. "
              f"A full scan over widths near {best[0]} gives Q.")
    else:
        print("\nNo width crosses the threshold inside its sizes; probe other widths.")

    save_probe(rows, estimates, None if best is None else {"width": best[0], "size_estimate": best[1]},
               dict(run_info, end_time=datetime.datetime.now().isoformat(timespec="seconds"),
                    stopped=stopped, finished=True))
    return probe


#######################
# MAIN

def get_args():
    parser = argparse.ArgumentParser(description="QUOPS Benchmark")
    parser.add_argument("--api", "-a", default="qiskit", help="Programming API: qiskit or cudaq", type=str)
    parser.add_argument("--backend_id", "-b", default=None,
                        help="qedclib backend id (default qasm_simulator for Qiskit; nvidia for CUDA-Q, density-matrix-cpu for exact noise)", type=str)
    parser.add_argument("--num_shots", "-s", default=1000, help="Number of shots", type=int)
    parser.add_argument("--num_qubits", "-n", default=0, help="Number of qubits (min = max = N)", type=int)
    parser.add_argument("--min_qubits", "-min", default=2, help="Minimum number of qubits (circuit width)", type=int)
    parser.add_argument("--max_qubits", "-max", default=6, help="Maximum number of qubits (circuit width)", type=int)
    parser.add_argument("--skip_qubits", "-k", default=1, help="Step between widths", type=int)
    parser.add_argument("--max_depth", "-d", default=None,
                        help="Largest depth (layer pairs) to scan at each width; default 3 x width, 0 = no cap", type=int)
    parser.add_argument("--size_step", default=0.0,
                        help="Smallest size increase between shapes at one width, as a fraction (e.g. 0.1 = 10%%); default 0 = every depth", type=float)
    parser.add_argument("--max_failures", default=1, help="Failed shapes before the scan stops (default 1)", type=int)
    parser.add_argument("--max_circuits", "-c", default=None, help="Random circuits per shape (default 10; probe 2)", type=int)
    parser.add_argument("--num_mirrors", default=None, help="Mirror samples per circuit (default 4; probe 1)", type=int)
    parser.add_argument("--seed", default=2026, help="Random seed", type=int)
    parser.add_argument("--noise", default="default", choices=["default", "quops"],
                        help=f"Noise model: default (qedclib's default model) or quops (depolarizing p1={P_1Q}, p2={P_2Q}; Q = 36 as in PRAQTICE)", type=str)
    parser.add_argument("--nonoise", "-non", action="store_true", help="Use Noiseless Simulator")
    parser.add_argument("--no_compile_once", action="store_true",
                        help="CUDA-Q: build and compile a new kernel per circuit (as in PRAQTICE; same results, ~100x slower)")
    parser.add_argument("--noplot", "-nop", action="store_true", help="Do not plot results")
    parser.add_argument("--probe", action="store_true",
                        help="Probe mode: a few shapes per width, few circuits, no stopping; estimates where the boundary lies (not a Q)")
    parser.add_argument("--points_per_width", default=3, help="Probe mode: shapes per width (default 3)", type=int)
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    if args.num_qubits > 0: args.min_qubits = args.max_qubits = args.num_qubits

    # save plots to files without opening windows
    import matplotlib
    matplotlib.use("Agg")

    noise = "none" if args.nonoise else args.noise
    try:
        if args.probe:
            run_probe(min_qubits=args.min_qubits, max_qubits=args.max_qubits, skip_qubits=args.skip_qubits,
                max_depth=args.max_depth, points_per_width=args.points_per_width,
                max_circuits=args.max_circuits or 2, num_mirrors=args.num_mirrors or 1,
                seed=args.seed, noise=noise, api=args.api, backend_id=args.backend_id, num_shots=args.num_shots,
                compile_once=not args.no_compile_once)
            sys.exit(0)
        run(min_qubits=args.min_qubits, max_qubits=args.max_qubits, skip_qubits=args.skip_qubits,
            max_depth=args.max_depth, size_step=args.size_step, max_circuits=args.max_circuits or 10, num_mirrors=args.num_mirrors or 4,
            seed=args.seed, noise=noise, max_failures=args.max_failures, api=args.api, backend_id=args.backend_id, num_shots=args.num_shots,
            compile_once=not args.no_compile_once, plot_results=not args.noplot)
    except ValueError as error:
        sys.exit(str(error))
