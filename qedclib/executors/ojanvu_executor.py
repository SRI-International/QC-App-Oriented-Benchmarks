#
# Ojanvu Quantum Cloud Executor Interface
#
# This module implements the QED-C 'executor' intercept and Qiskit BackendV2
# target definition for Ojanvu Planck 2, a room-temperature optical
# Hybrid Quantum-Classical System, using the native ojanvu Python SDK.
#
# Execution modes reported by the hardware API per circuit:
#   - NATIVE_OPTICAL      : Direct optical execution (single-qubit / separable circuits)
#   - NATIVE_CLIFFORD     : Exact 336-qubit stabilizer execution on optical hardware
#   - HYBRID_CIRCUIT_CUT  : Hybrid quantum-classical gate knitting (non-Clifford entangling)
#   - NATIVE_BLOCH        : Single-qubit Bloch approximation fallback (beyond cut budget)
#

import os
from ojanvu import OjanvuClient
from qiskit.circuit import Parameter, Reset, Delay, Measure
from qiskit.circuit.library import (
    IGate, XGate, YGate, ZGate, HGate, SGate, SdgGate, SXGate, SXdgGate,
    TGate, TdgGate, RXGate, RYGate, RZGate, PhaseGate, UGate, U1Gate, U2Gate, U3Gate,
    CXGate, CYGate, CZGate, SwapGate, RZZGate, CPhaseGate, CRZGate,
)
from qiskit.providers import BackendV2, Options
from qiskit.qasm2 import dumps as qasm2_dumps
from qiskit.transpiler import Target

verbose = False

PLANCK2_NUM_QUBITS = 336


class OjanvuPlanck2Backend(BackendV2):
    """Qiskit BackendV2 for Ojanvu Planck 2 (Hybrid Quantum-Classical System).

    Exposes a 336-qubit all-to-all Target with Planck 2's OpenQASM 2.0 basis
    gates so Qiskit transpilation (including QUOPS and volumetric benchmarks)
    works out of the box without routing overhead.
    """

    def __init__(
        self,
        device="planck2",
        num_qubits=PLANCK2_NUM_QUBITS,
        api_key=None,
        api_url=None,
    ):
        super().__init__(
            name=f"ojanvu_{device}",
            description=(
                "Ojanvu Planck 2 room-temperature optical Hybrid Quantum-Classical "
                "System (336 qubits, all-to-all optical connectivity)"
            ),
            backend_version="2.0",
        )
        self.device = device
        self.api_key = api_key
        self.api_url = api_url
        self._target = self._build_target(num_qubits)

    @staticmethod
    def _build_target(num_qubits):
        target = Target(
            description="Ojanvu Planck 2 all-to-all optical target",
            num_qubits=num_qubits,
        )
        theta = Parameter("theta")
        phi = Parameter("phi")
        lam = Parameter("lam")

        # All-to-all single-qubit and two-qubit OpenQASM 2.0 basis gates
        # Passing properties=None registers each instruction globally across all qubits/pairs.
        instructions = [
            IGate(), XGate(), YGate(), ZGate(), HGate(),
            SGate(), SdgGate(), SXGate(), SXdgGate(), TGate(), TdgGate(),
            RXGate(theta), RYGate(theta), RZGate(theta), PhaseGate(theta),
            UGate(theta, phi, lam), U1Gate(lam), U2Gate(phi, lam), U3Gate(theta, phi, lam),
            CXGate(), CYGate(), CZGate(), SwapGate(),
            RZZGate(theta), CPhaseGate(theta), CRZGate(theta),
            Measure(), Reset(), Delay(theta),
        ]
        for inst in instructions:
            target.add_instruction(inst, None)
        return target

    @property
    def target(self):
        return self._target

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls):
        return Options(shots=100)

    def run(self, run_input, **options):
        shots = options.get("shots", self.options.shots)
        return run(
            run_input,
            backend_name=self.name,
            backend=self,
            shots=shots,
            device=self.device,
            api_key=options.get("api_key", self.api_key),
            api_url=options.get("api_url", self.api_url),
        )


def get_backend(device="planck2", api_key=None, api_url=None, num_qubits=PLANCK2_NUM_QUBITS):
    """Return a Qiskit BackendV2 instance for Ojanvu Planck 2."""
    return OjanvuPlanck2Backend(
        device=device,
        num_qubits=num_qubits,
        api_key=api_key,
        api_url=api_url,
    )


class OjanvuResult(object):
    """Result wrapper matching QED-C's get_counts(qc=None), exec_time, and execution_mode interface."""

    def __init__(self, counts, exec_time=0.0, job_id=None, execution_mode=None):
        super().__init__()
        self.counts = counts
        self.exec_time = float(exec_time or 0.0)
        self.job_id = job_id
        self.execution_mode = execution_mode

    def get_counts(self, qc=None):
        return self.counts


def _trim_counts_to_clbits(raw_counts, num_clbits):
    if num_clbits <= 0:
        return dict(raw_counts or {})
    trimmed = {}
    for bstr, cnt in (raw_counts or {}).items():
        key = bstr.replace(" ", "")[-num_clbits:]
        trimmed[key] = trimmed.get(key, 0) + cnt
    return trimmed


def run(
    qc,
    backend_name,
    backend,
    shots=100,
    device="planck2",
    api_key=None,
    api_url=None,
    timeout_sec=180.0,
):
    """Execute a single QED-C circuit on Ojanvu Planck 2 (Hybrid Quantum-Classical System).

    Args:
        qc: Qiskit QuantumCircuit to execute.
        backend_name: Backend identifier string.
        backend: Provider backend instance (optional; may carry api_key/api_url/device).
        shots: Number of measurement shots.
        device: Ojanvu device name (default: 'planck2').
        api_key: Ojanvu API key (falls back to backend.api_key, then OJANVU_API_KEY env var).
        api_url: Ojanvu API URL (falls back to backend.api_url, then OJANVU_API_URL env var).
        timeout_sec: Job polling timeout in seconds.
    """
    resolved_device = device or getattr(backend, "device", "planck2")
    resolved_api_key = (
        api_key
        or getattr(backend, "api_key", None)
        or os.environ.get("OJANVU_API_KEY")
    )
    resolved_api_url = (
        api_url
        or getattr(backend, "api_url", None)
        or os.environ.get("OJANVU_API_URL")
    )

    if verbose:
        print(f"  ... executing circuit on backend={backend_name} device={resolved_device}")

    client_kwargs = {"api_key": resolved_api_key, "device": resolved_device}
    if resolved_api_url:
        client_kwargs["api_url"] = resolved_api_url
    client = OjanvuClient(**client_kwargs)

    qasm_str = qasm2_dumps(qc)
    job = client.run(circuit=qasm_str, shots=shots, name=getattr(qc, "name", "QEDC"))
    res = job.result(timeout_sec=timeout_sec, poll_interval_sec=0.5)

    counts = _trim_counts_to_clbits(res.get_counts(), qc.num_clbits)
    execution_mode = getattr(res, "execution_mode", None) or getattr(job, "execution_mode", None)
    job_id = getattr(res, "job_id", None) or getattr(job, "job_id", None)

    result = OjanvuResult(
        counts=counts,
        exec_time=getattr(res, "execution_time", 0.0),
        job_id=job_id,
        execution_mode=execution_mode,
    )

    if verbose:
        print(
            f"... result job_id={result.job_id} mode={result.execution_mode} "
            f"exec_time={result.exec_time:.3f}s"
        )

    return result


def run_batch(
    circuits,
    backend_name,
    backend,
    shots=100,
    device="planck2",
    api_key=None,
    api_url=None,
    timeout_sec=300.0,
):
    """Execute a batch of QED-C circuits on Ojanvu Planck 2 using 336Q parallel batch packing.

    Submits up to 100 circuits per POST /v1/jobs/batch call (pack=True, sync=True) so
    compatible NATIVE_OPTICAL, NATIVE_CLIFFORD, and HYBRID_CIRCUIT_CUT circuits pack
    side-by-side onto Planck 2's 336-qubit optical register in shared hardware jobs.
    """
    import json
    import urllib.request

    resolved_api_key = (
        api_key
        or getattr(backend, "api_key", None)
        or os.environ.get("OJANVU_API_KEY")
    )
    resolved_api_url = (
        api_url
        or getattr(backend, "api_url", None)
        or os.environ.get("OJANVU_API_URL")
        or "https://api.ojanvu.com"
    ).rstrip("/")

    all_results = []
    chunk_size = 100
    for start in range(0, len(circuits), chunk_size):
        chunk = circuits[start : start + chunk_size]
        payload = {
            "jobs": [
                {
                    "circuit": qasm2_dumps(qc),
                    "shots": int(shots),
                    "name": getattr(qc, "name", f"QEDC-{start + i}"),
                }
                for i, qc in enumerate(chunk)
            ],
            "sync": True,
            "pack": True,
            "allow_fallback": True,
        }
        req = urllib.request.Request(
            f"{resolved_api_url}/v1/jobs/batch",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {resolved_api_key}",
                "Content-Type": "application/json",
                "User-Agent": "QEDC-Ojanvu-Executor/2.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        batch_items = data.get("results") or []
        for qc, item in zip(chunk, batch_items):
            raw_counts = (item or {}).get("counts") or {}
            counts = _trim_counts_to_clbits(raw_counts, qc.num_clbits)
            all_results.append(
                OjanvuResult(
                    counts=counts,
                    exec_time=float((item or {}).get("execution_time") or 0.0),
                    job_id=(item or {}).get("job_id"),
                    execution_mode=(item or {}).get("execution_mode"),
                )
            )
    return all_results
