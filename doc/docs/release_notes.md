# Release Notes

The **QED-C Application-Oriented Benchmarks** suite is continually evolving, with issues fixed and enhancements made to add features.
This section presents a brief record of relevant changes made to each version that has been released. Latest version is at the top.

## Version 2.1 Release Notes

This version adds CUDA-Q implementations to more of the benchmarks.

### Release 2.1.1 - 22 December 2026

- **QFT methods 2 and 3 on CUDA-Q** -- Methods 2 and 3 of the Quantum Fourier Transform benchmark now run on CUDA-Q. Before, CUDA-Q ran only a measurement for these methods: method 2 always scored 0, and method 3 could report a perfect score for a circuit that did nothing. Tested against the exact expected results for every input from 2 to 6 qubits. `--use_midcircuit_measurement` (`-mid`) is still ignored on CUDA-Q.
- **Bug fix: QFT method 3** -- Method 3 stopped with an `IndexError` on Qiskit (since 2.0), because it was given input values out of range. The input is the number of qubits put in superposition, now chosen from 1 to the number of qubits.
- **QFT method 3 scoring** -- Method 3 is now scored against all the bitstrings a perfect machine returns, not only those that were measured. Before, a result that kept returning the same right bitstring scored 1.0, and a random result could score well above 0 with few shots. With few shots even a perfect machine misses some of the bitstrings at larger sizes, so use 1,000 shots or more for this method. Methods 1 and 2 are unchanged.
- **Bug fix: HHL fidelity from 3 input qubits** -- HHL scored many circuits against the wrong problem when they had 3 or more input qubits (8 or more qubits in all), because the problem was read back wrongly from the circuit's identifier (since July 2023). Without noise, fidelities at 10 to 13 qubits were about 0.01 to 0.6 instead of 1.0. Circuits with up to 2 input qubits were not affected, and the circuits themselves were always correct.
- **Bug fix: Quantum Reinforcement Learning** -- The benchmark did not start (since 2.0), because it still looked for modules in the old `_common` folder. Methods 1 and 3 now run, and method 2 finds its helper modules again; method 2 still requires `gymnasium` (`pip install gymnasium`). It runs on Qiskit only; the CUDA-Q version is not finished.
- **Bug fix: noise with `-pm` on the Qiskit simulator** -- With parallel execution (`-pm`), the simulator ignored a noise model given in `exec_options`: `--nonoise` still gave noisy results, and a model passed in `exec_options` was not used. The simulator now uses the same noise settings with and without `-pm`. Hardware backends are not affected: what is sent to a device is unchanged.
- **Ojanvu executor** -- An executor for the Ojanvu Planck 2 system has been added, alongside the existing BlueQubit executor, as another example of running the benchmarks through a custom executor. Run it with `run_all.py -b ojanvu` or the notebook `benchmarks-qiskit-modularized-Ojanvu.ipynb`; it needs the `ojanvu` package and an Ojanvu API key in `OJANVU_API_KEY`. See [Custom Executors](user_guide.md#custom-executors).

### Release 2.1.0 - 20 December 2026

- **Deutsch-Jozsa on CUDA-Q** -- Deutsch-Jozsa now runs on CUDA-Q as well as Qiskit (`--api cudaq`, or `run(api="cudaq")`). Tested on CUDA-Q 0.13 and 0.16 up to 28 qubits. Qiskit results are unchanged.
- **Grover's Search on CUDA-Q** -- Grover's Search now runs on CUDA-Q as well as Qiskit. Tested on CUDA-Q 0.13 and 0.16 from 2 to 20 qubits. The maximum is 20 qubits on CUDA-Q and stays at 8 on the other APIs, where the circuits grow much faster. CUDA-Q runs each multi-controlled gate as a single operation, so the circuit depth is much smaller than the transpiled depth on Qiskit. `--use_mcx_shim` has no effect on CUDA-Q.
- **Amplitude Estimation on CUDA-Q** -- Amplitude Estimation now runs on CUDA-Q as well as Qiskit, with the same limit of 8 qubits. Tested on CUDA-Q 0.13 and 0.16 with 1 to 3 state qubits. Qiskit results are unchanged.
- **Monte Carlo on CUDA-Q** -- Both methods of Monte Carlo Sampling now run on CUDA-Q as well as Qiskit, with the same limit of 10 qubits. Requires CUDA-Q 0.16 or later; on 0.13 it stops with a compiler error.
- **Multiple GPUs** -- The four new CUDA-Q benchmarks were also tested on four GPUs, both with one circuit per GPU (`-pm`) and with all GPUs sharing each circuit; Grover's Search up to 20 qubits.
- **Suite updates for CUDA-Q** -- The four new CUDA-Q benchmarks are in the `benchmarks-cudaq.ipynb` notebook (with noise, only Deutsch-Jozsa) and in the list of benchmarks that `run_all.py` can run on CUDA-Q. The default set that `run_all.py` runs is unchanged. Deutsch-Jozsa can now be run from `run_all.py` on Qiskit as well.
- **CUDA-Q version** -- CUDA-Q 0.16 or later is now the recommended version; see the CUDA-Q setup guide.
- **`--exec_options` restored** -- The `--exec_options` (`-e`) command-line option, left out of most benchmarks when they were restructured for 2.0, is back, and is now available in all benchmarks except Quantum Reinforcement Learning and QUOPS. It takes a JSON object, for example `-e '{"optimization_level": 0}'` on Qiskit or `-e '{"option": "fp64"}'` on CUDA-Q. It can be combined with `--nonoise`, which used to discard it, and it now works on Qiskit, where it used to fail. Invalid JSON stops the run with an error message.
- **CUDA-Q execution options** -- `exec_options` now accepts target options such as `{"option": "fp64"}` in a dict as well as in a JSON string; in a dict they were ignored. `noise_model` now works in a JSON string too. With MPI, target options are still not used, as before.
- **CUDA-Q warmup at target setup** -- The automatic warmup circuit now runs when `set_execution_target()` is first called, as on Qiskit, instead of in the first `execute_circuits()` call. It no longer counts in the batch time reported for parallel runs, and a seed set after the target gives the same results on the first run as on later ones. No warmup circuit is sent to remote devices. `execute.auto_warmup = False` still turns it off. Note that CUDA-Q also compiles each kernel the first time it runs; on CUDA-Q 0.16 this adds about 0.1 s to the first circuit of a benchmark, which the warmup does not remove.
- **CUDA-Q gate counts** -- The two-qubit gate count on CUDA-Q now includes every controlled gate once, whatever its number of controls, as on Qiskit. Before, gates with more than one control and controlled-H gates were left out. The counts of the benchmarks that already ran on CUDA-Q are unchanged.
- **Bug fix: Monte Carlo method 1** -- Method 1 failed with an `AttributeError` on NumPy 2, and its fidelities were wrong: the results were scored with the wrong number of state qubits (since 2.0), without the scaling that method 1 applies to the estimated value, and against a single expected value. Even without noise the results spread over the values nearest to the exact answer; they are now compared with that expected spread, so the fidelity is close to 1 on an ideal simulator. Method 2 is unchanged and stays the default, because its circuits are much shorter; the benchmark's README explains the choice.
- **Bug fix: method 2 of MaxCut, Image Recognition and Hydrogen Lattice** -- Method 2, the optimizer loop, stopped with an error (since 2.0) when `--max_batch_size` was set, because the batched path only supports method 1. In MaxCut and Image Recognition the default value was enough to cause this, so method 2 could not be run from the command line. `--max_batch_size` now applies to method 1 only in these benchmarks. Method 1 is unchanged.
- **Bug fix: benchmark name missing from the output** -- Most benchmarks no longer printed their name when a run started (since 2.0), so it was hard to tell runs apart. Each run prints its name again, once, also with MPI.
- **Bug fix: CUDA-Q noise carried over to later runs** -- A noise model given in `exec_options` stayed in use for every later CUDA-Q run in the same Python session (since 2.0), so a notebook or a server could give noisy results without asking for noise. It now applies to that run only, as on Qiskit. A model set with `set_noise_model()` still stays in use until it is changed.

## Version 2.0 Release Notes 

This version constitutes a major refactor of the entire benchmark repository. For the previous repository structure, use branch **master-260411-v1.2.2**.

### Release 2.0.12 - 10 December 2026

- **Bug fix: HamLib on CUDA-Q 0.16 and later** -- `SpinOperator.for_each_term()` was removed in CUDA-Q 0.16, so HamLib runs that group commuting terms (for example `-obs -gm simple`) failed with an `AttributeError` on CUDA-Q 0.16 and 0.17. The CUDA-Q HamLib kernel now reads each term's coefficient and Pauli word directly, padding the word to the full qubit count because newer CUDA-Q leaves identity qubits out of a term. Tested on CUDA-Q 0.13, 0.16 and 0.17, including 32-34 qubit runs on 4 GPUs.
- **QUOPS size step** -- `--size_step` (or `run(size_step=...)`) thins the depths scanned at each width: with `--size_step 0.1` a shape is kept only if its size is at least 10% above the last shape kept at that width. By default every depth is scanned, so the number of shapes per width grows with the width (61 at width 24, 251 at width 100); with a 10% step it stays at about 18. The scan still goes in increasing size and stops at the first failure, so Q can be up to one step below the boundary. The step is saved with the run and shown in the plot labels. The default (0) is unchanged.
- **QUOPS Omega on hardware** -- Omega is now reported on devices, computed as defined in the QUOPS paper from the QPU execution time the backend reports for the BR and RR circuits of the shape at Q; on IBM this is the job's execution spans. If the backend reports no execution time, Omega is not given. Fake backends (for example `fake_fez`) now report Omega too, as simulator throughput like the other simulators. Each shape in the results has a new `time_reported` field.
- **QUOPS device checks** -- Each shape now records the physical qubits its circuits ran on (`physical_qubits`, Qiskit backends) and the mean polarization of its REF circuits (`reference_mean`). If the REF circuits, short Clifford layers that any working device runs almost perfectly, come back near random (mean polarization 0.25 or less), QUOPS prints a warning naming the qubits and stops the scan, since the device or those qubits are faulty. A run in which no shape has a polarization no longer fails at the plotting step; it is saved and reports that there is nothing to plot. qedclib's Qiskit `execute_circuits` keeps the last transpiled circuits in `last_transpiled_circuits`.
- **Bug fix: QUOPS noise label on CUDA-Q** -- With the default noise setting, CUDA-Q runs were labeled "QED-C default noise model" although qedclib sets no noise model on CUDA-Q by default; they are now labeled "noiseless (no default noise model on this target)".
- **QUOPS reference version** -- QUOPS in this release follows the PRAQTICE reference code as of September 2026: shapes are scanned in increasing size, each is tested with a bootstrap lower bound, and the scan stops at the first failure. In November 2026 the reference code moved to a finite-sample (Hoeffding) test by default and a declared set of shapes measured in full and then tested as a family; those changes are not included.

### Release 2.0.11 - 18 November 2026

- **QUOPS progress shows Q** -- Each shape's progress line now ends with the Q over the shapes finished so far, so a run that is stopped or doesn't finish still shows it.
- **QUOPS saves after each shape** -- `QUOPS-results.json` is now written after every shape, not only at the end. A file saved before the run ends has `"finished": false`, and its Q comes from the shapes saved so far (Omega is not computed for it). The final save sets `"finished": true`. `load_data` and `plot_results` work on either.
- **QUOPS probe saves its results** -- `--probe` (`run_probe()`) now writes `__data/<backend_id>/QUOPS-probe.json`: the shapes probed, the estimated size per width where lambda reaches the threshold, and the best estimate. It is saved after each shape too. A probe never replaces `QUOPS-results.json`.

### Release 2.0.10 - 17 November 2026

- **QUOPS on hardware** -- QUOPS now runs its circuits through the qedclib execution engine, one batch (one job) per shape, so it runs on any backend qedclib supports; tested on IBM `fake_fez` and on the IBM device `ibm_fez`. Each mirror circuit has barriers between its four parts and is transpiled at optimization level 1, so the transpiler can't cancel the mirror; on a device backend QUOPS prints each shape's two-qubit gate count before and after transpiling. Omega is not reported on hardware. A run can be stopped between shapes (`request_cancel()`), and the shapes finished so far are saved.
- **QUOPS noise** -- QUOPS now uses the same noise settings as the other benchmarks: by default the simulator's qedclib noise model, `--nonoise` (or `noise="none"`) for noiseless runs. `--noise quops` selects the depolarizing model of the reference code (1-qubit error 0.002, 2-qubit error 0.05), which gives Q = 36; this was the default in 2.0.9 under the name `depolarizing`.
- **QUOPS probe mode** -- `--probe` (or `run_probe()`) runs a few shapes per width with few circuits, without stopping at failures, and estimates for each width the size where the polarization reaches the threshold. Use it to choose the widths for a full scan, for example before using device time. It doesn't report a Q.
- **Bug fix: noisy simulator transpilation (Qiskit)** -- With a noise model, the Qiskit simulator path transpiled to the noise model's basis gates without the `optimization_level`, `layout_method` and `routing_method` given in `exec_options`, so Qiskit's default level 2 was always used. With Qiskit 2.5 and the default noise model's basis (cx, id, rx, ry, rz, sx), level 2 produced circuits that were not equivalent to the input for some circuits: QUOPS mirror circuits, and some Grover's Search and Amplitude Estimation circuits, which lowered their fidelity at some sizes (for example Grover's at 2 qubits, about 0.66 instead of 0.98). These options are now passed on, and when no optimization level is given this path now uses level 1, which produced correct circuits for all benchmarks tested. Fidelities of the other benchmarks on the noisy simulator change slightly, because level 1 optimizes less than level 2.

### Release 2.0.9 - 15 November 2026

- **New benchmark: QUOPS (preview)** -- Added `qedcbench/quops`, an implementation of the QUOPS benchmark from *Benchmarking the computational power of quantum computers* (arXiv:2609.12146), following the PRAQTICE reference code. QUOPS scans random circuit shapes (width and size) in increasing size, estimates each shape's process polarization with mirror circuit fidelity estimation (BR, RR and REF ensembles), and reports Q, the size of the largest passing shape, and the rate Omega. Runs on Qiskit (Aer) and CUDA-Q (CPU or GPU) from the command line, from `quops_benchmark.run()`, or from its notebook; results are saved to `__data/<backend_id>/QUOPS-results.json` and plots to `__images/<backend_id>/`. This preview runs on simulators only; execution on hardware is planned. QUOPS is not part of the suite notebooks or `run_all.py`. See the [QUOPS README](https://github.com/SRI-International/QC-App-Oriented-Benchmarks/blob/master/qedcbench/quops/README.md).
- **QUOPS requires pandas** -- pandas is not added to the base install; QUOPS reports `pip install pandas` if it is missing.
- **Bug fix: HamLib data suffix** -- A data suffix set through `metrics.data_suffix` was overwritten by the empty default when no environment variable was set; it now takes precedence, then the command-line argument and environment variable.
- **Notebook fix** -- Corrected the BlueQubit executor class reference in `benchmarks-qiskit.ipynb`.

### Release 2.0.8 - 19 July 2026

- **Hybrid parallel GPU execution (CUDA-Q)** -- Added support for combining statevector expansion across multiple GPUs with parallel circuit execution. For example, with 32 GPUs and `gpus_per_circuit=4`, 8 circuits execute in parallel where each circuit uses 4 GPUs to expand the available state space by 2 qubits. Enabled by running with MPI, setting `parallel=True`, and `gpus_per_circuit` to an even divisor of total available GPUs. Currently supported in the Hamlib benchmark via the `-gpc` CLI flag.
- **Qiskit 2.5 compatibility** -- Fixed execution timing extraction to work with both Qiskit 2.0 and 2.5. Qiskit 2.5 changed the `execution_spans` metadata structure, exposing `.duration` directly rather than requiring `['__value__']['spans'][0].duration`. The timing extraction code now handles both formats with a `hasattr` check. Pre-2.5 code paths are marked for future removal.
- **Parameterized circuit execution** -- `execute_circuits()` now accepts an optional `params` argument for executing a single circuit template with multiple parameter sets. Pass a list of dicts or a `(names, values)` tuple; the execute module handles parameter binding internally. Works with both Qiskit and CUDA-Q backends. Surfaced through `submit_circuits()` as well for use in parameterized benchmarks.

### Release 2.0.7 - 23 June 2026

- **Bug fix: missing package data** — MaxCut instance files (`.txt`, `.sol`) and Hydrogen Lattice solution files (`.sol`) were not included in pip-installed packages, causing "problem not found" errors. Added to `pyproject.toml` package-data patterns.
- **Bug fix: image recognition** — Fixed undefined `benchmark_name` variable in the Qiskit implementation that caused `save_app_metrics` to fail.

### Release 2.0.6 - 14 June 2026

- **Parallel execution support (experimental)** — Added infrastructure for parallel circuit execution across both Qiskit and CUDA-Q backends at two levels. **Circuit-level**: when `execute.parallel_execution = True`, `execute_circuits()` distributes circuits for simultaneous execution — on Qiskit by mapping onto disjoint qubit regions of a single QPU, on CUDA-Q by distributing across multiple GPUs via MPI (single-node and multi-node). **Group-level**: `execute_circuit_groups()` accepts groups of circuits with per-group shot counts; each group's circuits are parallelized via partition mapping while groups with different shot counts execute sequentially. This enables parallel execution of sampling-based observable estimation workflows (e.g., Pauli commuting groups with weighted shot distribution). Includes qubit width validation and graceful fallback to sequential when parallelization is not available. See [Parallel Execution](parallel_execution.md) for details.
- **Qiskit parallel features** — Topology+error-aware partition mapping selects low-error qubit regions on the device. Mixed-width circuit support packs circuits of different widths into available partitions. Array batching submits all circuits as one job via Qiskit `ParallelExperiment`. High-error partitions are filtered (default threshold 2% avg gate error). **Requires additional packages**: `pip install qiskit-experiments networkx` (not included in base install since Qiskit itself is optional).
- **Timing decomposition** — The execute module now exposes `last_transpile_time`, `last_exec_time`, and `last_elapsed_time` after each `execute_circuits()` call, enabling callers to report accurate timing breakdowns. Quantum execution time is extracted from hardware result metadata (execution_spans) when available, giving the true QPU time independent of queue wait and transpilation overhead. The Hamlib observable benchmark reports all three: total elapsed, quantum execution time, and transpile/overhead time.
- **Removed deprecated execution pipeline** — The old one-circuit-at-a-time `submit_circuit`/`throttle_execution`/`finalize_execution` pipeline has been removed (~810 lines). All Qiskit benchmarks now use the array-based `submit_circuits`/`execute_circuits` path. QRL benchmark converted; unused benchmark variants (hhl_benchmark_km, hamlib_v1, WIP tfim/mbl) removed.
- **Improved benchmark timing accuracy** — Moved the Qiskit transpiler warmup from `execute_circuits()` to `set_execution_target()`, so the ~4s one-time transpiler initialization cost is no longer included in benchmark execution timing. Also improved the warmup circuit to fully prime Aer's batch execution path, eliminating a ~2ms first-circuit timing artifact.

### Release 2.0.5 - 27 May 2026

- **Bug fix: backend switching** — Fixed stale IBM session/sampler state persisting when switching between backends (e.g., IBM → IonQ), causing gate validation errors. State is now fully reset on each call to `set_execution_target`.
- **Bug fix: IBM API credentials** — The execution engine now reads `IBM_API_TOKEN` from the environment alongside `IBM_INSTANCE`, instead of always using the saved token. Warns when instance is set without a matching token, and provides a clear error message on authentication failure (403).
- **Bug fix: cloud simulator batching** — `max_batch_size=1` (for cancel responsiveness) is now applied only to local simulators. Cloud backends like `ionq_simulator` batch all circuits together as expected.
- **Hardened CUDA-Q execution** — Added error handling and `KeyboardInterrupt` propagation around `cudaq.sample()` in all execution paths. Improved signal handling in `run_all.py` for more reliable Ctrl-C termination during GPU execution.
- **Server UI: cancel status** — Benchmarks that have not yet started when the user cancels a run now show "CANCELLED" instead of remaining as "pending".
- **Fixed HamLib notebook imports** for v2 repository structure.
- **Documentation**: clarified Qiskit/CUDA-Q install steps for pip users.
- Updated PAL (known issues) documentation for accuracy.

### Release 2.0.4 - 19 May 2026

- **Benchmark Runner Web UI (experimental)**: Added a preliminary browser-based interface for executing benchmarks. Select benchmarks, configure run parameters (API, backend, qubits, shots), and launch execution from the browser. Live progress updates, a console output panel streaming benchmark output in real time, and volumetric positioning plots displayed after completion. Includes backend presets dropdown, data file management, and run cancellation support. To try it: `cd server && uvicorn app:app --port 8088` (requires `pip install fastapi uvicorn`).
- Fixed IBM job tags exceeding the 8-tag limit on large circuit batches.
- Added cancellation support in qiskit and cudaq execute modules (`request_cancel()`).

### Release 2.0.3 - 18 May 2026

- **Documentation improvements**: User Guide now presents both installation options (pip install vs clone) up front. Quick Start mentions pip install as an alternative. Dependency requirements (numpy, matplotlib, Qiskit/CUDA-Q packages) documented in both guides.
- Added `qedcbench/README.md` with benchmark listing and usage examples for repo browsers.
- Updated `qedclib/README.md` example to use the `qedclib.execute` import pattern.
- Created starter examples in [qedclib-examples](https://github.com/quantumcomputingdata/qedclib-examples) and [qedcbench-examples](https://github.com/quantumcomputingdata/qedcbench-examples) repos for pip install users.

### Release 2.0.2 - 12 May 2026

- **Metrics save separated from plotting**: `plot_metrics()` no longer saves data as a side effect. Each benchmark's `run_circuits()` now calls `metrics.save_app_metrics(benchmark_name, method=method)` explicitly after `finalize_all_groups()`. This makes the save visible and controllable.
- **Simplified data file keys**: Data file keys changed from `"Benchmark Results - Quantum Fourier Transform (1) - Qiskit"` to `"Quantum Fourier Transform (1)"`. The API name is now stored as a separate `"api"` field in the data record. **Breaking change**: existing `__data/DATA-*.json` files must be regenerated.
- **Simplified imports**: After `initialize()` or `get_kernel()`, the execute module is available as `qedclib.execute`. Use `ex = qedclib.execute` instead of `import execute as ex`. Metrics are always available as `qedclib.metrics`. All standard benchmarks updated to use this pattern.
- Added CLI benchmark runner (`python -m qedcbench.run_all`) for running a standard set of benchmarks from the command line with a combined volumetric plot.
- Created dedicated qedclib Guide documentation page with API reference, execution paths, and metrics workflow.
- Updated README to support both `pip install` and repository cloning workflows.
- Published `qedcbench` package to PyPI (`pip install qedcbench`).

### Release 2.0.1 - 9 May 2026

- General performance improvements to Qiskit execution logic
- Added `metrics.get_circuit_metrics()` and `metrics.get_group_metrics()` accessor functions for clean retrieval of collected metrics data.
- Added test script `05_submit_with_metrics.py` demonstrating the submit/finalize/get metrics flow.
- Execution engine cleanup: threaded `job.result()`, timing function extraction, sampler timing fix.

### Release 2.0.0 - 5 May 2026

#### Repository Restructure: qedclib + qedcbench

The repository has been split into two packages, both installable with a single `pip install -e .`:
- **qedclib** — the execution and metrics library (formerly `_common/`). Import as `import qedclib`.
- **qedcbench** — the 17 benchmark applications (moved into `qedcbench/` directory). Import as `from qedcbench.hidden_shift import hs_benchmark`.

Code that previously used `from _common import metrics` should change to `from qedclib import metrics`.

#### Three-Function Benchmark API

All 16 benchmarks now expose a standard three-function interface for independent circuit creation, execution, and plotting:
```python
all_qcs, metrics = benchmark.get_circuits(min_qubits=2, max_qubits=8, ...)
benchmark.run_circuits(all_qcs, backend_id="qasm_simulator", ...)
benchmark.plot_results(...)
```
The convenience `run(**kwargs)` function calls all three and routes arguments automatically. Variational benchmarks (maxcut, hydrogen_lattice, image_recognition, VQE, QRL) support `get_circuits` for method 1 (fidelity); method 2 optimizer loops remain in a dedicated `run_method2()`.

#### Array-Based Execution Path

The execution engine (`qedclib/qiskit/execute.py` and `qedclib/cudaq/execute.py`) now uses a batch-oriented API:
- `execute_circuits(circuits, num_shots)` — execute an array of circuits
- `process_circuit_results(circuits_info, results)` — map results back to metrics
- `submit_circuits(circuits_dict, num_shots)` — convenience wrapper for the above
- `compute_all_circuit_metrics(all_qcs)` — batch circuit depth/gate metrics

The older single-circuit pipelined execution functions (`submit_circuit`, `throttle_execution`, `finalize_execution`) remain for backward compatibility but are no longer used by any benchmark.

#### Auto-Warmup (CUDA-Q)

The first call to `execute_circuits()` in CUDA-Q now automatically runs a tiny 1-qubit circuit to prime the JIT compiler before executing the user's circuits. This eliminates the JIT compilation overhead from the first benchmark circuit's timing, without requiring any flags or special handling. The per-benchmark `--warmup` CLI option has been removed. To disable auto-warmup, set `execute.auto_warmup = False`.

#### Batched Execution

When `max_batch_size` (`-mbs`) is set, `run()` alternates between circuit creation and execution rather than creating all circuits up front. Circuits are created one qubit width at a time (up to `max_circuits` per width) and accumulated until adding another width would exceed the batch limit. The accumulated batch is then executed before continuing to the next set of widths. Batch boundaries always align with qubit-width boundaries — a width's circuits are never split across batches.

This reduces peak memory usage for large sweeps, particularly on GPU backends where many simultaneous state vectors can cause out-of-memory errors.

```bash
python qft_benchmark.py --min_qubits 2 --max_qubits 20 -c 3 --max_batch_size 10
```

#### Per-Circuit Execution Timing

Each circuit now records its own execution time individually:

- **CUDA-Q**: Times each `cudaq.sample()` call directly, rather than dividing the batch total evenly.
- **Qiskit (Aer simulator)**: Extracts per-experiment `time_taken` from results.
- **Qiskit (IBM hardware)**: Divides `execution_spans` duration evenly across circuits in the batch. Per-width timing requires batched execution (`-mbs`).
- **Qiskit (IonQ, IQM)**: Falls back to `elapsed_time / N` when backends report `time_taken=0`.

Elapsed-time overhead (queue wait, network) is distributed proportionally by execution time across circuits in a batch.

#### Job Status & Error Handling

The execution engine now includes robust job management for hardware backends:

- **Retry logic**: `job.result()` is retried up to 40 times at 15-second intervals, with early detection of cancelled or errored jobs.
- **Status polling**: Job status is checked before blocking on results, with comfort dots printed while queued or running (in verbose mode).
- **Result validation**: Warns if the number of results returned doesn't match the number of circuits submitted, and pads missing results. Warns if actual shot count differs from requested.
- **Empty counts guard**: Circuits that return empty measurement counts (e.g., from cancelled jobs) are skipped during result processing to avoid division-by-zero errors.

These improvements apply to both `qedclib/qiskit/execute.py` and `qedclib/cudaq/execute.py`.

#### Noise Model via exec_options

Both Qiskit and CUDA-Q now support setting the noise model through `exec_options`, eliminating the need to import the execute module directly:
```python
exec_options = {"noise_model": "default"}   # built-in depolarization model
exec_options = {"noise_model": None}        # no noise (noiseless simulation)
exec_options = {"noise_model": my_model}    # custom noise model object
```

#### Simplified Init API

New helper functions in `qedclib` reduce boilerplate:
- `qedc_set_api("qiskit")` — set the default API once
- `qedc_get_kernel("kernel_name")` — one-line kernel loading with auto-detection
- `qedc_is_leader()` — MPI leader check abstraction

#### Updated Benchmark Notebooks

`benchmarks-qiskit.ipynb` and `benchmarks-cudaq.ipynb` now use grouped `app_args` and `exec_args` dictionaries, matching the pattern used in the HamLib observables notebooks. Each benchmark cell is two lines:
```python
from quantum_fourier_transform import qft_benchmark
qft_benchmark.run(method=1, **app_args, **exec_args)
```

#### Modularized Notebooks

A new set of modularized notebooks splits benchmark execution into three independent parts (Get Circuits, Run Circuits, Plot Results), allowing any part to be customized while reusing the others:

- **benchmarks-qiskit-modularized.ipynb** — baseline, all parts use QED-C defaults
- **benchmarks-qiskit-modularized-IBM.ipynb** — custom Part 2 for execution on IBM hardware
- **benchmarks-qiskit-modularized-IQM.ipynb** — custom Part 2 for execution on IQM hardware
- **benchmarks-qiskit-modularized-MQT.ipynb** — custom Part 1 for circuit generation from MQT Bench

Results analysis uses an `execution_handler` callback pattern via `ex.init_execution(handler)` and `ex.process_circuit_results()`, replacing manual iteration over result indices.

#### Braket & Cirq Notebooks (Unmaintained)

The Braket and Cirq suite notebooks have been renamed to `zz-benchmarks-braket.ipynb` and `zz-benchmarks-cirq.ipynb` and marked as unmaintained. These APIs are not actively tested; community contributions are welcome.

#### Streamlined Notebook Configuration

The `benchmarks-qiskit.ipynb` setup cell now presents backend configurations (simulator, IBM Cloud, IBM Platform, IonQ, BlueQubit) as self-contained blocks — uncomment the one you need. Noise model options are consolidated inline. The separate custom options cell has been removed.

#### Simplified Thin Wrappers

Benchmark wrappers (e.g. `maxcut/maxcut_benchmark.py`) now use `run(**kwargs)` forwarding instead of manually listing all parameters. The `api` argument selects the implementation; `backend_id` defaults to `"qasm_simulator"` if not provided.

#### Qiskit 2.x Estimator Migration

The `hydrogen_lattice` and `hamlib` benchmarks have been updated for the Qiskit 2.x Estimator API:
- `Estimator` → `StatevectorEstimator` / `BackendEstimatorV2`
- New call format: `estimator.run([(qc, operator)])`
- Result extraction: `result[0].data.evs.item()`

#### Windows Compatibility

Fixed `UnicodeEncodeError` on Windows terminals (cp1252) by replacing the Greek xi character (ξ) with ASCII "xi" in metrics output.

#### Bug Fixes

- Fixed `get_appname_from_title()` crash when plot title missing expected delimiter
- Fixed `run_objective_function()` in hydrogen_lattice to work with newer scipy (COBYLA minimum function evaluation requirement)
- Fixed test imports for restructured package layout (hydrogen_lattice, hamiltonian_simulation)
- Removed duplicate benchmark files (`grovers/qiskit/grovers_benchmark.py`, `amplitude_estimation/qiskit/ae_benchmark.py`)

---

## Version 1.2 Release Notes 

This is the last stable version of the earlier benchmark repository structure. For convenience in running externally developed work with no changes, a branch names master-260414 contains source code for this version.

### Release 1.2.1 - 14 April 2026

- **Parallel Execution Logic modifed to use GPU Cluster Size** The pair of options that was implemented earlier to support parallel execution of circuits in hamlib has been modifed. The options **--parallel_mode** and **--num_gpus** have been removed and replaced with the **--gpus_per_cluster (-gpc)** option, which indicates the number of GPUs that cluster together to execute a single circuit. E.g., if you have 16 GPUs and set -gpc to 1, then you could execute 16 circuits in parallel. with 1 GPU used for each execution. The default is to use ALL GPUs in a cluster if MPI is enabled. This is the option which provides more qubits by distributing the state vector across all of the GPUs. The "hybrid" mode in which you might set -gpc to a number other than 1 is not yet implemented.
    
- **Refactor of API-specific Execution Logic** This set of changes consolidated and normalized the result object returned from execution of a quantum circuit across all APIs.  The ExecutionResult object provides the get_counts() method which returns a dictionary of measurment results.  The counts dict can be populated in serverl methods unique to the API.

### Release 1.2.0 - 11 April 2026

- **Added Support for Parallel Circuit Execution** The Hamlib benchmark on CUDA-Q now supports an execution mode in which a subset of circuits generated for the selected Hamiltonian simulation are executed in parallel in order to reduce the total execution time.

### Release 1.1.0 - 25 January 2026

- **Completed Refactoring of API-specific kernel Files** All benchmarks are now structured so that API-specific code, e.g for Qiskit or CUDA-Q, is contained in a correspondingly named sub-directory. The primary benchmark file resides at the benchmark directory level and is API-agnostic.  The --app (-a) command line argument is used to specify the name of the API, cudaq or qiskit, from which the appropriate kernel code will be dynamically imported.

### Release 1.0.0 - Prior to 12 November 2025

- **Multiple Years of Development and Testing** Since 2019, QED-C has been working to develop, test, and polish the complete set of benchmark programs.

<br>
&nbsp;&copy;&nbsp;2025 Quantum Economic Development Consortium (QED-C). All Rights Reserved.
