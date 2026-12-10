# QUOPS - Prototype Benchmark Program

QUOPS measures how large a circuit a quantum computer can run reliably, and how fast it delivers
useful operations at that size. It is described in *Benchmarking the computational power of quantum
computers* [[1]](#references), and this implementation follows the reference code maintained in the
PRAQTICE repository [[2]](#references).

> **Status: preview.** Runs on simulators (Qiskit Aer, and CUDA-Q on CPU or GPU) and, through the
> QED-C execution library, on Qiskit hardware backends; tested on IBM `ibm_fez` and `ibm_kingston`.
> It follows the PRAQTICE reference code as of September 2026 (commit `2fb6e9a`). The reference code
> has since (November 2026) moved to a different statistical test and a declared set of shapes
> tested as a family; those changes are not in this version.

## Problem outline

QUOPS reports two numbers for a device:

- **Q**, the capability score: the size *s* (the number of gate operations) of the largest random
  circuit the device runs with a mean process polarization above the threshold 1/√e ≈ 0.61.
- **Ω** (omega), the rate: how many useful operations per second the device delivers at that size.
  On a simulator this is a wall-clock figure, not a hardware rate.

Circuits are described by their *shape*, a width *w* (qubits) and a size *s*. Only shapes in the
*utility cone* w² ≤ s ≤ w³ count towards Q.

## Benchmarking

The benchmark scans shapes in increasing size, from `min_qubits` to `max_qubits`, and tests each one:

1. Build `max_circuits` random circuits of that shape (layers of two-qubit and single-qubit gates).
2. Turn each circuit into mirror circuits, each run `num_mirrors` times with `num_shots` shots, in
   three ensembles (mirror circuit fidelity estimation, MCFE):
   - **BR**: the circuit followed by a randomly compiled inverse,
   - **RR**: a randomly compiled circuit followed by a randomly compiled inverse,
   - **REF**: no circuit, only the random single-qubit Clifford layers that start and end every
     mirror circuit, to measure state preparation and measurement errors.
3. Combine the three as λ = γ(BR) / (√γ(RR) · √γ(REF)), which cancels most of the error that does
   not come from the circuit itself, and bootstrap a lower confidence bound on λ.
4. The shape passes if that lower bound is above 1/√e. The scan stops after `max_failures` failed
   shapes (default 1), keeping the total chance of a false pass at 5%.

Q is the size of the largest passing shape in the utility cone. Each run is saved to
`__data/<backend_id>/QUOPS-results.json`, and two plots are saved under `__images/<backend_id>/`:

<p align="center">
<img align=center src="../../doc/docs/images/quops/quops_shape_scan.jpg" width="700" />
</p>

*Fig 1. Shapes tested, inside the utility cone; green passed, red failed, the circled point gives Q.*

<p align="center">
<img align=center src="../../doc/docs/images/quops/quops_polarization.jpg" width="700" />
</p>

*Fig 2. Mean MCFE polarization for each shape, one line per width, with the 1/√e threshold.*

Both runs above use the QUOPS noise model (`--noise quops`: depolarizing, 1-qubit error 0.002,
2-qubit error 0.05, the model of the reference code [[2]](#references)), which gives Q = 36 at
(w=5, s=36). By default QUOPS uses qedclib's noise model for the simulator, as the other benchmarks
do; on Qiskit that model gives Q of roughly 350-400, at widths 8-11.

## Running the benchmark

From the command line, in the folder where results should be written:

```
python qedcbench/quops/quops_benchmark.py                 # Qiskit Aer, qedclib's default noise model
python qedcbench/quops/quops_benchmark.py --noise quops   # QUOPS noise model: Q = 36
python qedcbench/quops/quops_benchmark.py -a cudaq --noise quops   # CUDA-Q on the GPU (nvidia target)
python qedcbench/quops/quops_benchmark.py --nonoise       # noiseless: every shape passes
python qedcbench/quops/quops_benchmark.py --probe -min 6 -max 12   # estimate where the boundary is (not a Q)
python qedcbench/quops/quops_benchmark.py -min 12 -max 24 --size_step 0.1   # larger widths: sizes at least 10% apart
python qedcbench/quops/quops_benchmark.py -b fake_fez -max 3 -c 3 --num_mirrors 2   # an IBM fake backend
```

From Python or a notebook (`quops_benchmark.ipynb` in this folder):

```python
from qedcbench.quops import quops_benchmark
result = quops_benchmark.run(api="qiskit", min_qubits=2, max_qubits=6)
quops_benchmark.plot_results("qasm_simulator")      # remake the plots from saved data
```

Main options (`python quops_benchmark.py --help` lists all): `min_qubits`/`max_qubits`,
`max_depth` (default 3 × width), `max_circuits` (default 10), `num_mirrors` (default 4),
`num_shots` (default 1000), `max_failures` (default 1), `noise` (`default`, `quops` or `none`;
`--nonoise` on the command line), `api` (`qiskit` or `cudaq`) and `backend_id` (a qedclib backend
id; for CUDA-Q, the target, e.g. `density-matrix-cpu`). `exec_options` are passed to qedclib as for
the other benchmarks (with `noise = "default"`, a `noise_model` given there is used).

**Probe mode** (`--probe`, or `quops_benchmark.run_probe(...)`): a cheap estimate of where the
boundary lies before a full scan, for example on hardware. It runs a few shapes per width
(`--points_per_width`, default 3), 2 circuits × 1 mirror each unless `-c` / `--num_mirrors` are given,
never stops at a failure, and prints for each width the size where λ reaches 1/√e. It doesn't report a Q.
The shapes and estimates are saved to `__data/<backend_id>/QUOPS-probe.json` (after each shape and at
the end); a probe doesn't replace `QUOPS-results.json`.

**Size step** (`--size_step`, or `run(size_step=...)`): by default the scan runs every depth at each
width, so the number of shapes per width grows with the width (61 at width 24, 251 at width 100).
With `--size_step 0.1` it keeps a shape only if its size is at least 10% above the last one kept at
that width: about 18 shapes per width whatever the width (202 shapes for widths 12 to 24, instead of
595). The scan still goes in increasing size and stops at the first failure; Q can be up to one step
below the boundary. The step is saved with the run and shown on the plots.

**Hardware:** circuits run through qedclib, one batch per shape, so any qedclib backend can be used.
Each circuit has barriers between its four parts and is transpiled at optimization level 1, so the
transpiler can't cancel the mirror; on a device backend QUOPS prints each shape's two-qubit gate count
before and after transpiling. On a device, Omega uses the QPU execution time the backend reports for
the BR and RR circuits (on IBM, the job's execution spans); if the backend reports none, Omega is not
given. On simulators and fake backends it is the simulator's throughput, not a hardware rate. A run can be stopped between shapes
(`qedclib.execute.request_cancel()`); the shapes finished so far are saved.

QUOPS is not part of the suite notebooks or `run_all.py`; run it on its own.

## Implementation notes

- The scan loop is in `quops_benchmark.py`; `qiskit_kernel/quops_kernel.py` and
  `cudaq_kernel/quops_kernel.py` build the circuits, which run through qedclib; shared math,
  statistics and plotting are in `_common/quops_fctns.py`.
- The CUDA-Q kernel runs every mirror circuit through one kernel compiled once, which is much faster
  than compiling a kernel per random circuit.
- Differences from the reference code [[2]](#references): the scan stops at the first failure
  instead of measuring all declared shapes and then testing them as a family, and the Qiskit kernel
  is our own (the reference code is CUDA-Q only).
- Requires `pandas` in addition to the base packages.

## References

[1] Timothy Proctor et al. (2026).
    Benchmarking the computational power of quantum computers.
    [`arXiv:2609.12146`](https://arxiv.org/abs/2609.12146)

[2] PRAQTICE, QUOPS reference implementation (CUDA-Q).
    [`sandialabs/PRAQTICE, quops branch`](https://github.com/sandialabs/PRAQTICE/tree/quops/quops/implementations/cudaq)
