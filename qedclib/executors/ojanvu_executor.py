#
# Ojanvu Quantum Cloud Executor Interface
#
# This module implements the 'executor' intercept for execution on Ojanvu Planck 2
# room-temperature optical quantum hardware using the native ojanvu Python SDK.
#

import os
from ojanvu import OjanvuClient
from qiskit.qasm2 import dumps as qasm2_dumps

verbose = False


class OjanvuResult(object):
    """Result wrapper matching QED-C's get_counts(qc=None) and exec_time interface."""

    def __init__(self, counts, exec_time=0.0, job_id=None):
        super().__init__()
        self.counts = counts
        self.exec_time = float(exec_time or 0.0)
        self.job_id = job_id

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


def run(qc, backend_name, backend, shots=100, device="planck2", timeout_sec=180.0):
    """Execute a single QED-C circuit on Ojanvu Planck 2 via OjanvuClient."""
    if verbose:
        print(f"  ... executing circuit on backend={backend_name} device={device}")

    api_key = os.environ.get("OJANVU_API_KEY")
    client = OjanvuClient(api_key=api_key, device=device)

    qasm_str = qasm2_dumps(qc)
    job = client.run(circuit=qasm_str, shots=shots, name=getattr(qc, "name", "QEDC"))
    res = job.result(timeout_sec=timeout_sec, poll_interval_sec=0.5)

    counts = _trim_counts_to_clbits(res.get_counts(), qc.num_clbits)
    result = OjanvuResult(
        counts=counts,
        exec_time=getattr(res, "execution_time", 0.0),
        job_id=getattr(res, "job_id", None),
    )

    if verbose:
        print(f"... result job_id={result.job_id} exec_time={result.exec_time:.3f}s")

    return result
