# User Guide

This guide covers installing, configuring, and running the **QED-C Application-Oriented Benchmarks** — a suite of 17 application-level quantum computing benchmarks with built-in performance metrics. It also describes **qedclib**, the execution engine that powers the benchmarks and can be used independently in your own projects.

For a quick first run, see the [Quick Start](./quick_start.md). This guide provides the complete reference.

## Installation

There are two ways to install and use the benchmarks:

### Option 1: pip install (run benchmarks immediately)

```bash
pip install qedcbench
pip install qiskit qiskit-aer   # if you don't have Qiskit already
python -m qedcbench.run_all
```

This installs both **qedcbench** (the 17 benchmark applications) and **qedclib** (the execution engine). A quantum SDK (Qiskit or CUDA-Q) must be installed separately, as these are not included as package dependencies. For CUDA-Q, add `-a cudaq` to the run command instead of installing the Qiskit packages.

You can run the standard benchmark suite, customize parameters, run individual benchmarks, or import benchmark modules programmatically. See the [top-level README](https://github.com/SRI-International/QC-App-Oriented-Benchmarks#readme) for command-line examples.

For standalone use of the execution engine without the benchmarks: `pip install qedclib`. See the [qedclib Guide](qedclib_guide.md) and [qedclib-examples](https://github.com/quantumcomputingdata/qedclib-examples) for usage.

### Option 2: Clone the repository (full source, notebooks, editable)

```bash
git clone https://github.com/SRI-International/QC-App-Oriented-Benchmarks.git
cd QC-App-Oriented-Benchmarks
pip install -e .
```

This gives you the full source code, Jupyter notebooks for interactive exploration, and the ability to modify benchmarks. Changes to `.py` files take effect immediately. The rest of this guide assumes this approach.

### Dependencies

Both options require `numpy`, `matplotlib`, and a quantum computing SDK:

```bash
pip install numpy matplotlib
pip install qiskit qiskit-aer qiskit-ibm-runtime   # for Qiskit
```

For CUDA-Q, install `cuda-quantum` instead of the Qiskit packages. See the [Setup Guides](setup/README.md) for platform-specific instructions.

Some benchmarks have additional dependencies (e.g., `scipy` for Hamiltonian Simulation and HamLib). See individual benchmark directories for details.

## Repository Structure

The repository installs two Python packages:

```
QC-App-Oriented-Benchmarks/
├── qedclib/              # Execution and metrics library
│   ├── qiskit/           # Qiskit execution backend
│   ├── cudaq/            # CUDA-Q execution backend
│   ├── cirq/             # Cirq execution backend (limited)
│   ├── braket/           # Braket execution backend (limited)
│   └── ocean/            # Ocean execution backend (MaxCut only)
├── qedcbench/            # The 17 benchmark applications
│   ├── hidden_shift/
│   ├── quantum_fourier_transform/
│   ├── hamlib/
│   └── ...
├── doc/                  # Documentation
└── pyproject.toml        # Package configuration
```

## Running Benchmarks

After installation (see above), you can run benchmarks from within the repo or copy benchmark scripts and notebooks anywhere on your system and run them from there.

### From the Command Line

Navigate to the `qedcbench` directory and run a benchmark as a module or script:

```bash
cd qedcbench
python -m hidden_shift.hs_benchmark --api qiskit --min_qubits 2 --max_qubits 8 --num_shots 1000
```

Or navigate to the benchmark directory and run the script directly:

```bash
cd qedcbench/bernstein_vazirani
python bv_benchmark.py --api qiskit --min_qubits 2 --max_qubits 10 --num_shots 1000
```

Use `--help` or `-h` for a full list of options:

```bash
python bv_benchmark.py -h
```

### Common Arguments

| Argument | Short | Description | Default |
|----------|-------|-------------|---------|
| `--api` | `-a` | Quantum SDK (`qiskit`, `cudaq`) | `qiskit` |
| `--min_qubits` | | Minimum circuit width | varies |
| `--max_qubits` | | Maximum circuit width | varies |
| `--num_shots` | `-s` | Shots per circuit | 1000 |
| `--num_circuits` | `-c` | Circuits per qubit group | 3 |
| `--backend_id` | `-b` | Backend/simulator name | `qasm_simulator` |
| `--method` | `-m` | Algorithm variant (where applicable) | 1 |
| `--max_batch_size` | `-mbs` | Max circuits to execute at a time (see below) | None |

### Batched Execution

By default, `run()` creates all circuits up front and then executes them as a single batch. For large sweeps this can use excessive memory, particularly on GPU backends.

When `--max_batch_size` (`-mbs`) is set, the benchmark alternates between circuit creation and execution: it creates all circuits for one qubit width at a time (up to `max_circuits`), accumulates widths until adding another would exceed the batch limit, then executes the accumulated batch before continuing. Batch boundaries always fall on qubit-width boundaries — a width's circuits are never split across batches.

```bash
# Execute at most 10 circuits at a time, creating one width at a time
python qft_benchmark.py --min_qubits 2 --max_qubits 20 --max_circuits 3 --max_batch_size 10
```

Within each batch, `max_batch_size` also controls how many circuits are submitted to the backend in a single execution call. For example, if a batch contains 9 circuits and `max_batch_size` is 10, all 9 are submitted at once. If the batch contains 12 (because a single width produced 12 circuits), they are submitted in chunks of 10 and 2.

### Parallel Execution

The `--parallel` (`-pm`) flag enables parallel circuit execution, distributing circuits across multiple execution targets for faster completion:

```bash
# Qiskit — maps circuits onto disjoint qubit regions of a large QPU
python qft_benchmark.py -a qiskit -pm

# CUDA-Q — distributes circuits across GPUs via MPI
mpirun -np 4 python -m mpi4py qft_benchmark.py -a cudaq -pm
```

If parallel execution is not possible (device too small, no MPI, single GPU), circuits execute sequentially with an informational message.

For CUDA-Q, the `--gpus_per_circuit` (`-gpc`) flag controls distributed statevector execution, where multiple GPUs cooperate to simulate circuits with larger qubit counts:

```bash
# All 4 GPUs share the statevector (maximum qubit capacity)
mpirun -np 4 python -m mpi4py benchmark.py -a cudaq -gpc 4
```

For full details on parallel and distributed statevector execution modes, see [Parallel Execution](parallel_execution.md).

### From Jupyter Notebooks

Suite notebooks are provided in `qedcbench/` for running multiple benchmarks with shared configuration:

1. Start Jupyter: `jupyter notebook`
2. Open a suite notebook (e.g., `qedcbench/benchmarks-qiskit.ipynb`)
3. Configure the first cell with your backend and execution options
4. Run individual benchmark cells

#### Modularized Notebooks

The modularized notebooks demonstrate the three-part API (get_circuits, run_circuits, plot_results) with explicit control over each step. A base notebook shows all three parts using QED-C defaults, and variant notebooks show how to substitute custom code for individual parts:

| Notebook | Customizes |
|----------|-----------|
| `benchmarks-qiskit-modularized.ipynb` | Baseline — all parts use QED-C defaults |
| `benchmarks-qiskit-modularized-IBM.ipynb` | **Part 2** — execution on IBM hardware |
| `benchmarks-qiskit-modularized-IQM.ipynb` | **Part 2** — execution on IQM hardware |
| `benchmarks-qiskit-modularized-MQT.ipynb` | **Part 1** — circuit generation from MQT Bench |

Each notebook defines an **execution handler** that processes results per circuit (computing fidelity, storing metrics). This is the recommended pattern for custom analysis — see Part 3 in any modularized notebook.

#### Python Script Example

A standalone script is also provided for running benchmarks programmatically:

```bash
python qedcbench/run_benchmark_example.py
```

This runs anywhere after `pip install -e .` and demonstrates the three-step API in minimal code.

### Execution Options

Additional execution options can be passed via `exec_options` dict in notebooks or as keyword arguments:

```python
exec_options = {
    "noise_model": "default",      # Built-in depolarization noise
    "optimization_level": 1,       # Qiskit transpiler optimization (0-3)
}

benchmark.run(**app_args, **exec_options)
```

On the command line, pass them as JSON with `--exec_options` (`-e`). Use `--nonoise` (`-non`) to turn simulator noise off; the two can be combined:

```bash
python bv_benchmark.py --nonoise
python bv_benchmark.py --exec_options '{"optimization_level": 0}'
python bv_benchmark.py --api cudaq --exec_options '{"option": "fp64"}'
```

### Custom Executors

An executor is a function that runs a circuit in place of the normal Qiskit execution path. It lets the benchmarks run on a service that has its own client library rather than a Qiskit backend. Pass it in `exec_options` under the key `"executor"`:

```python
exec_options = {"executor": my_executor.run, "device": "cpu"}
```

The benchmark calls it once for each circuit, as `run(qc, backend_name, backend, shots=num_shots, **options)`, where `options` are the remaining entries of `exec_options` (here `device`). The circuit is passed as the benchmark built it, without transpiling. The function returns the counts, either as a dict or as an object with a `get_counts()` method. Execution time is measured around each call.

Two executors are included in `qedclib/executors/`:

- **BlueQubit** (`bluequbit_executor.py`): runs on BlueQubit's simulators. An example is in `benchmarks-qiskit.ipynb`, commented out.
- **Ojanvu** (`ojanvu_executor.py`): runs on the Ojanvu Planck 2 system. It needs the `ojanvu` package and an Ojanvu API key in the environment variable `OJANVU_API_KEY`. Use `-b ojanvu` with `run_all.py`, for example `python -m qedcbench.run_all -b ojanvu --benchmarks bernstein_vazirani -min 3 -max 4 -c 1 -s 100`, or the notebook `benchmarks-qiskit-modularized-Ojanvu.ipynb`.

To add your own, copy one of these files and change the call to your service.

### Running on Hardware

By default, benchmarks run on local simulators. To run on real hardware:

1. Configure your provider credentials (see [Setup Guides](./setup/README.md))
2. Set the `backend_id` to your hardware target
3. Reduce `max_qubits` and `num_circuits` to avoid excessive costs

```bash
python bv_benchmark.py --backend_id ibm_fez --max_qubits 6 --num_circuits 1 --num_shots 1000
```

**Important:** Hardware execution may incur billing costs. Start with small circuits and few shots.

## Understanding Results

### Metrics

As benchmarks execute, the following metrics are collected and reported for each qubit-width group:

| Metric | Description |
|--------|-------------|
| **Creation Time** | Time spent creating and transpiling circuits on the classical machine |
| **Execution Time** | Time spent running on the quantum backend (excludes queue wait) |
| **Elapsed Time** | Total wall-clock time including queue wait |
| **Hellinger Fidelity** | Similarity between measured and ideal output distributions (0 to 1) |
| **Normalized Fidelity** | Hellinger fidelity normalized to account for maximally noisy output |
| **Circuit Depth** | Number of gate layers in the algorithm |
| **Transpiled Depth** | Gate count after transpilation to a standard gate set (`rx`, `ry`, `rz`, `cx`) |

### Output Files

When benchmarks run, results are saved to the current working directory:

- `__data/DATA-{backend_id}.json` — Metrics data in JSON format, keyed by benchmark name (e.g. `"Quantum Fourier Transform (1)"`).
- `__images/{backend_id}/` — Generated plot images (JPG/PDF)

### Plotting

After execution, `plot_results()` generates bar charts showing metrics across qubit widths. Plots are displayed inline in Jupyter or saved to `__images/`.

## Supported Platforms

| Platform | Status | Backends |
|----------|--------|----------|
| **Qiskit** | Fully supported | Aer simulator, IBM hardware (via qiskit-ibm-runtime) |
| **CUDA-Q** | Fully supported | Local GPU simulator, NVIDIA cloud (NVQC) |
| **Cirq** | Limited (out of date) | Local simulator |
| **Braket** | Limited (out of date) | AWS simulators and hardware |
| **Ocean** | MaxCut only | D-Wave quantum annealer |

For platform-specific setup instructions, see the [Setup Guides](./setup/README.md).

## Available Benchmarks

The suite includes 17 benchmarks organized by complexity level. All benchmarks are located under `qedcbench/`.

Each benchmark directory contains its own `README.md` with algorithm-specific documentation, including:
- Algorithm description and motivation
- Circuit construction approach
- Expected results and interpretation
- Benchmark-specific options

To see the documentation for a specific benchmark:
```
qedcbench/{benchmark_name}/README.md
```

For example: `qedcbench/hidden_shift/README.md`, `qedcbench/hamlib/README.md`.

## Enabling Compiler Optimizations

The Qiskit benchmarks support compiler optimizations via `exec_options`:

```python
exec_options = {
    "optimization_level": 3,    # Qiskit transpiler optimization level
}
```

Custom transformers (in `qedclib/transformers/`) and third-party tools can also be enabled. See the suite notebook's configuration cells for examples of available optimizations including:
- `qiskit_passmgr` — custom Qiskit pass manager
- `tket_optimiser` — Quantinuum t|ket⟩ optimization
- `trueq_rc` — True-Q randomized compiling

## Architecture

### Three-Function Benchmark API

All benchmarks expose a standard interface:

```python
from qedcbench.hidden_shift import hs_benchmark

# 1. Create circuits
circuits = hs_benchmark.get_circuits(min_qubits=2, max_qubits=8, num_shots=1000, api="qiskit")

# 2. Execute circuits
hs_benchmark.run_circuits(circuits, backend_id="qasm_simulator")

# 3. Plot results
hs_benchmark.plot_results()
```

The convenience function `run(**kwargs)` calls all three and routes arguments automatically:

```python
hs_benchmark.run(min_qubits=2, max_qubits=8, num_shots=1000, api="qiskit", backend_id="qasm_simulator")
```

### Dynamic Module Loading

The benchmarks support multiple quantum computing APIs without hard-coding imports. When you specify `--api qiskit` (or pass `api="qiskit"`), the system dynamically loads the appropriate kernel implementation and execution backend. This is handled internally by `qedclib.initialize()` — you don't need to interact with it directly when running benchmarks normally.

---

## The qedclib Execution Engine

All of the benchmark code in this suite is built on top of **qedclib**, a quantum circuit execution engine that manages backend configuration, circuit submission, batched execution, per-circuit timing extraction, and automatic performance metrics collection. It supports both Qiskit and CUDA-Q, with multi-GPU parallelization via MPI.

While qedclib was developed to power these benchmarks, it is also available as a **standalone library** for use in your own quantum computing projects — any application that needs to execute circuits at scale and collect performance data. It is published independently on [PyPI](https://pypi.org/project/qedclib/) (`pip install qedclib`).

For the full qedclib API reference, execution paths, metrics workflow, and backend configuration examples, see the **[qedclib Guide](./qedclib_guide.md)**.

## Upgrading from v1.x

If you have existing code that uses the previous repository structure, here is what changed and how to update:

**Benchmarks have moved** from the top level into `qedcbench/`:
```
# Old:  cd hidden_shift && python hs_benchmark.py
# New:  cd qedcbench/hidden_shift && python hs_benchmark.py
```

**Imports changed** from `_common` to `qedclib`:
```python
# Old:
from _common import metrics
from _common import qcb_mpi as mpi

# New:
from qedclib import metrics
from qedclib import qcb_mpi as mpi
```

The `_common` directory no longer exists. All imports must use `qedclib`.

**Package imports** now use the `qedcbench` prefix:
```python
# Old:
from hidden_shift import hs_benchmark

# New:
from qedcbench.hidden_shift import hs_benchmark
```

**Installation** is now done with `pip install -e .` at the repo root, replacing the old `setup.py`.

For full compatibility with v1.x, use branch [master-260411-v1.2.2](https://github.com/SRI-International/QC-App-Oriented-Benchmarks/tree/master-260411-v1.2.2).

## Developer Notes

This section is for developers working on the repository source code.

### Setup

After cloning the repository, install in editable mode from the repo root:

```bash
pip install -e .
```

This registers both `qedclib` and `qedcbench` as importable packages that point to your local source. Changes to `.py` files take effect immediately without re-installing. You only need to re-run `pip install -e .` if you modify `pyproject.toml`.

### Repository Layout

```
QC-App-Oriented-Benchmarks-master/
├── pyproject.toml              # Package definition (provides qedclib + qedcbench)
├── qedclib/                    # Execution library
│   ├── __init__.py             # Public API
│   ├── api.py                  # Dynamic loader, init, kernel discovery
│   ├── metrics.py              # Metrics collection and plotting
│   ├── batched.py              # Batched execution (batched_run)
│   ├── qiskit/execute.py       # Qiskit execution backend
│   └── cudaq/execute.py        # CUDA-Q execution backend
├── qedcbench/                  # Benchmarks (17 benchmarks + notebooks)
│   ├── __init__.py             # Registers benchmark root with qedclib
│   ├── {benchmark}/            # Each benchmark has its own directory
│   ├── benchmarks-*.ipynb      # Suite and modularized notebooks
│   └── run_benchmark_example.py
├── doc/                        # Documentation (mkdocs)
│   ├── docs/                   # Source .md files (this user guide, etc.)
│   ├── mkdocs.yml              # Navigation config
│   └── site/                   # Generated HTML (python -m mkdocs build)
└── server/app.py               # FastAPI doc server
```

### Documentation

Documentation source is in `doc/docs/`. To build:

```bash
cd doc
python -m mkdocs build
```

To serve locally for preview:

```bash
cd doc
python -m mkdocs serve
```

Or use the FastAPI server (serves the built site with additional features):

```bash
python server/app.py
```

### Key Conventions

- **No `__init__.py` in API subdirectories** (`qedclib/qiskit/`, `qedclib/cudaq/`, etc.) — this avoids namespace conflicts with vendor packages.
- **Benchmark directories keep `__init__.py`** — needed for `from qedcbench.{name} import ...` imports.
- **`ex = qedclib.execute`** — after `initialize()` or `get_kernel()`, the execute module is available as `qedclib.execute`. Use `ex = qedclib.execute` for a short reference. Metrics are always available as `qedclib.metrics`.
- **Absolute paths** — use `os.path.dirname(os.path.abspath(__file__))` in benchmark files, never relative paths.
- **`sys.path.insert` lines** — keep these in benchmark files; they're needed for benchmark-local imports (e.g., `hamlib/_common/`).

<br>
&copy; 2025 Quantum Economic Development Consortium (QED-C). All Rights Reserved.
