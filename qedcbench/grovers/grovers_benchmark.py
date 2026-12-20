'''
Grovers Search Benchmark Program
(C) Quantum Economic Development Consortium (QED-C) 2024.

Three key functions, each independently callable:
  - get_circuits(): Create benchmark circuits (std + app args)
  - run_circuits(): Execute circuits and collect metrics (exec args)
  - plot_results(): Draw circuits and plot metrics (plot args)
  - run(): Convenience that calls all three
'''

import inspect
import time
import numpy as np

import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import qedclib
from qedclib import get_kernel, is_leader, metrics, qcb_mpi
from qedclib.backend_utils import api_display_name, resolve_exec_options

benchmark_name = "Grovers Search"

np.random.seed(0)
verbose = False

# Circuit size grows significantly with num_qubits (due to mcx gate)
MAX_QUBITS = 8

# CUDA-Q runs the mcx gate as a single operation, so its circuits stay small; the limit here
# is the fidelity calculation, which covers all 2**num_qubits outcomes
MAX_QUBITS_CUDAQ = 20


def _check_cudaq_multi_gpu(api=None):
    """Reject CUDA-Q multi-GPU execution, which Grover's does not support."""
    qcb_mpi.init()
    selected_api = api or qedclib.get_api()
    if selected_api == "cudaq" and qcb_mpi.size > 1:
        raise RuntimeError(
            "CUDA-Q multi-GPU execution is currently not supported for Grover's benchmark."
        )


############### Get Circuits

def get_circuits(
    # Standard args (common across benchmarks)
    min_qubits=2, max_qubits=6, skip_qubits=1,
    max_circuits=3,
    # App-specific args
    use_mcx_shim=False,
    api=None,
):
    """Create Grovers Search benchmark circuits.

    Standard args (common to all benchmarks):
        min_qubits: smallest circuit width (default 2)
        max_qubits: largest circuit width (default 6, clamped to 8, or 20 for cudaq)
        skip_qubits: increment between widths (default 1)
        max_circuits: max circuits per qubit group (default 3)

    App-specific args:
        use_mcx_shim: use MCX shim gate decomposition (default False)
        api: programming API; None = use set_api() value (default None)

    Returns (all_qcs, circuit_metrics) — nested circuit dict and creation metrics.
    """

    _check_cudaq_multi_gpu(api)
    # Load the API-specific circuit kernel for this benchmark (e.g. qiskit or cudaq)
    kernel = get_kernel("grovers_kernel", api=api)

    qubit_limit = MAX_QUBITS_CUDAQ if (api or qedclib.get_api()) == "cudaq" else MAX_QUBITS
    if max_qubits > qubit_limit:
        print(f"INFO: {benchmark_name} benchmark is limited to a maximum of {qubit_limit} qubits.")
        max_qubits = qubit_limit

    max_qubits = max(2, max_qubits)
    min_qubits = min(max(2, min_qubits), max_qubits)
    skip_qubits = max(1, skip_qubits)

    if use_mcx_shim:
        print("... using MCX shim")

    # Build circuits at each qubit width, with max_circuits random marked items per width
    all_qcs = {}
    for num_qubits in range(min_qubits, max_qubits + 1, skip_qubits):

        num_circuits = min(2 ** (num_qubits), max_circuits)

        print(f"************\nCreating [{num_circuits}] circuits with num_qubits = {num_qubits}")
        all_qcs[str(num_qubits)] = {}

        # Select unique random marked items as circuit inputs
        if 2**(num_qubits) <= max_circuits:
            s_range = list(range(num_circuits))
        else:
            s_range = np.random.randint(1, 2**(num_qubits), num_circuits + 10)
            s_range = list(dict.fromkeys(s_range))[0:max_circuits]

        # Create each circuit with a different marked item and store in the dict
        for s_int in s_range:
            circuit_id = s_int

            ts = time.time()
            n_iterations = int(np.pi * np.sqrt(2 ** num_qubits) / 4)
            qc = kernel.GroversSearch(num_qubits, s_int, n_iterations, use_mcx_shim)
            metrics.store_metric(num_qubits, circuit_id, 'create_time', time.time() - ts)

            all_qcs[str(num_qubits)][str(circuit_id)] = qc

    return all_qcs, metrics.circuit_metrics


############### Result Analysis (used by run_circuits)

def analyze_and_print_result(qc, result, num_qubits, num_shots, marked_item=None):
    """Compare measured results against Grover's analytical distribution and compute fidelity."""
    counts = result.get_counts(qc)
    if verbose: print(f"For type {marked_item} measured: {counts}")

    correct_dist = grovers_dist(num_qubits, marked_item)
    if verbose: print(f"Marked item: {marked_item}, Correct dist: {correct_dist}")

    fidelity = metrics.polarization_fidelity(counts, correct_dist)
    return counts, fidelity

def grovers_dist(num_qubits, marked_item):
    """Compute the analytical probability distribution after optimal Grover iterations."""
    n_iterations = int(np.pi * np.sqrt(2 ** num_qubits) / 4)
    dist = {}
    for i in range(2**num_qubits):
        key = bin(i)[2:].zfill(num_qubits)
        theta = np.arcsin(1/np.sqrt(2 ** num_qubits))
        if i == int(marked_item):
            dist[key] = np.sin((2*n_iterations+1)*theta)**2
        else:
            dist[key] = (np.cos((2*n_iterations+1)*theta)/(np.sqrt(2 ** num_qubits - 1)))**2
    return dist


############### Run Circuits

def run_circuits(all_qcs,
    num_shots=100, max_batch_size=None,
    backend_id=None, provider_backend=None,
    hub="ibm-q", group="open", project="main",
    exec_options=None, context=None, api=None,
    parallel=False, do_fidelities=True,
):
    """Execute benchmark circuits and collect metrics.

    Args:
        all_qcs: circuit dict from get_circuits()
        num_shots: measurement shots per circuit (default 100)
        max_batch_size: max circuits per batch; None = no limit (default None)
        backend_id: backend identifier (default None = qasm_simulator)
        provider_backend: provider backend instance (default None)
        hub, group, project: IBMQ credentials (defaults "ibm-q"/"open"/"main")
        exec_options: additional execution options dict (default None)
        context: context identifier for metrics (default None)
        api: programming API if not already initialized (default None)
        parallel: enable parallel circuit execution (default False)
    """
    _check_cudaq_multi_gpu(api)
    get_kernel("grovers_kernel", api=api)
    ex = qedclib.execute
    ex.verbose = verbose

    if context is None:
        context = f"{benchmark_name} Benchmark"

    # Result handler: called for each circuit after execution completes
    def execution_handler(qc, result, num_qubits, circuit_id, num_shots):
        num_qubits = int(num_qubits)
        if not do_fidelities:
            return
        counts, fidelity = analyze_and_print_result(qc, result, num_qubits, num_shots,
                marked_item=int(circuit_id))
        metrics.store_metric(num_qubits, circuit_id, 'fidelity', fidelity)

    # Set up execution target and submit all circuits as a batch
    ex.init_execution(execution_handler)
    ex.set_execution_target(backend_id, provider_backend=provider_backend,
            hub=hub, group=group, project=project, exec_options=exec_options,
            context=context)

    ex.compute_all_circuit_metrics(all_qcs)
    ex.parallel_execution = parallel
    ex.submit_circuits(all_qcs, num_shots=num_shots, max_batch_size=max_batch_size)
    metrics.finalize_all_groups()

    metrics.save_app_metrics(benchmark_name)


############### Plot Results

def plot_results(
    num_shots=100, max_circuits=3,
    api=None, draw_circuits=True, plot_results=True,
):
    """Draw sample circuit and plot benchmark metrics.

    Args:
        num_shots: shots, for plot subtitle (default 100)
        max_circuits: circuit reps, for plot subtitle (default 3)
        api: programming API name for plot title (default None)
        draw_circuits: draw a sample circuit diagram (default True)
        plot_results: generate metrics plots (default True)
    """
    kernel = get_kernel("grovers_kernel", api=api)

    if is_leader():
        if draw_circuits:
            kernel.kernel_draw()

        if plot_results:
            options = {"shots": num_shots, "reps": max_circuits}
            metrics.plot_metrics(
                f"Benchmark Results - {benchmark_name} - {api_display_name(api)}",
                options=options)


############### Run (convenience)

def run(**kwargs):
    """Create circuits, execute, and plot. Accepts any arg from
    get_circuits(), run_circuits(), or plot_results()."""

    # Print the title once: with MPI only the leader prints after init()
    qedclib.qcb_mpi.init()
    print(f"{benchmark_name} Benchmark Program - {kwargs.get('api') or qedclib.get_api()}")

    # If max_batch_size set, use batched create-execute loop to limit memory
    if kwargs.get('max_batch_size') is not None:
        from qedclib.batched import batched_run
        return batched_run(get_circuits, run_circuits, plot_results, **kwargs)

    # Partition incoming arguments to the function that accepts them
    def _for(func):
        return {k: kwargs[k] for k in kwargs if k in inspect.signature(func).parameters}

    # Step 1: Create the benchmark circuits
    metrics.init_metrics()
    all_qcs, circuit_metrics = get_circuits(**_for(get_circuits))

    # Step 2: Execute circuits on the target backend
    run_circuits(all_qcs, **_for(run_circuits))
    metrics.end_metrics()

    # Step 3: Draw sample circuit and plot metrics
    plot_results(**_for(plot_results))


#######################
# MAIN

import argparse
def get_args():
    parser = argparse.ArgumentParser(description="Grovers Search Benchmark")
    parser.add_argument("--api", "-a", default=None, help="Programming API", type=str)
    parser.add_argument("--backend_id", "-b", default=None, help="Backend Identifier", type=str)
    parser.add_argument("--num_shots", "-s", default=100, help="Number of shots", type=int)
    parser.add_argument("--num_qubits", "-n", default=0, help="Number of qubits", type=int)
    parser.add_argument("--min_qubits", "-min", default=2, help="Minimum number of qubits", type=int)
    parser.add_argument("--max_qubits", "-max", default=6, help="Maximum number of qubits", type=int)
    parser.add_argument("--skip_qubits", "-k", default=1, help="Number of qubits to skip", type=int)
    parser.add_argument("--max_circuits", "-c", default=3, help="Maximum circuit repetitions", type=int)
    parser.add_argument("--use_mcx_shim", action="store_true", help="Use MCX Shim")
    parser.add_argument("--max_batch_size", "-mbs", default=None, help="Max circuits per execution batch", type=int)
    parser.add_argument("--nonoise", "-non", action="store_true", help="Use Noiseless Simulator")
    parser.add_argument("--exec_options", "-e", default=None, help="Additional execution options to be passed to the backend", type=str)
    parser.add_argument("--skip_fidelity", action="store_true", help="Skip fidelity calculation")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose")
    parser.add_argument("--noplot", "-nop", action="store_true", help="Do not plot results")
    parser.add_argument("--nodraw", "-nod", action="store_true", help="Do not draw circuit diagram")
    parser.add_argument("--parallel", "-pm", action="store_true", help="Enable parallel circuit execution")
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    verbose = args.verbose
    if args.num_qubits > 0: args.min_qubits = args.max_qubits = args.num_qubits

    run(min_qubits=args.min_qubits, max_qubits=args.max_qubits,
        skip_qubits=args.skip_qubits, max_circuits=args.max_circuits,
        num_shots=args.num_shots, use_mcx_shim=args.use_mcx_shim,
        backend_id=args.backend_id,
        exec_options=resolve_exec_options(args),
        api=args.api, max_batch_size=args.max_batch_size,
        do_fidelities=not args.skip_fidelity,
        draw_circuits=not args.nodraw, plot_results=not args.noplot,
        parallel=args.parallel)
