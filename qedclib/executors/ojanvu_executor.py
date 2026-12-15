#
# Ojanvu Planck 2 Executor Interface
#
# This module implements the QED-C 'executor' intercept for execution on
# Ojanvu Planck 2 room-temperature quantum hardware via Ojanvu Quantum Cloud
# (https://cloud.ojanvu.com, PyPI: `pip install ojanvu`).
#

import os

verbose = False


class OjanvuResult:
    """Wraps an Ojanvu Quantum Cloud job result in QED-C's standard Result interface."""

    def __init__(self, ojanvu_result):
        self.ojanvu_result = ojanvu_result
        self.counts = dict(getattr(ojanvu_result, "counts", None) or {})
        self.job_id = getattr(ojanvu_result, "job_id", None)
        self.exec_time = float(getattr(ojanvu_result, "execution_time", 0.0) or 0.0)

    def get_counts(self, qc=None):
        return self.counts


def _circuit_to_qasm2(qc) -> str:
    """Convert a Qiskit QuantumCircuit (or raw OpenQASM string) to OpenQASM 2.0."""
    if isinstance(qc, str):
        return qc
    try:
        from qiskit import qasm2
        return qasm2.dumps(qc)
    except Exception:
        return qc.qasm()


def run(qc, backend_name="planck2", backend=None, shots=100, api_key=None, **kwargs):
    """Execute a QED-C benchmark circuit on Ojanvu Planck 2 via Ojanvu Quantum Cloud.

    Pass `executor=ojanvu_executor.run` to any QED-C benchmark's `run()` function.
    Authentication uses `api_key`, a pre-configured `OjanvuClient` passed as `backend`,
    or the `OJANVU_API_KEY` environment variable.
    """
    if backend is not None and hasattr(backend, "run"):
        client = backend
    else:
        from ojanvu import OjanvuClient

        token = api_key or os.environ.get("OJANVU_API_KEY")
        if not token:
            raise ValueError(
                "Ojanvu API key required. Set OJANVU_API_KEY or pass api_key=... in exec_options."
            )
        client = OjanvuClient(api_key=token)

    qasm = _circuit_to_qasm2(qc)

    if verbose:
        print(f"  ... executing circuit on Ojanvu backend={backend_name} shots={shots}")

    job = client.run(qasm, shots=int(shots))
    oj_res = job.result()

    if verbose:
        print(f"  ... completed job_id={getattr(oj_res, 'job_id', None)} time={getattr(oj_res, 'execution_time', None)}s")

    return OjanvuResult(oj_res)
