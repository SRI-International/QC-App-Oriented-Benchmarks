'''
Quantum Fourier Transform Benchmark Program - v2 Architecture Prototype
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
from qedclib import get_kernel, is_leader, metrics
from qedclib.backend_utils import api_display_name, resolve_exec_options

benchmark_name = "Quantum Fourier Transform"

np.random.seed(0)
verbose = False
num_resets = 1


############### Get Circuits

def get_circuits(
    # Standard args (common across benchmarks)
    min_qubits=2, max_qubits=8, skip_qubits=1,
    max_circuits=3, method=1,
    # App-specific args
    use_midcircuit_measurement=False, input_value=None,
    api=None,
):
    """Create QFT benchmark circuits.

    Standard args (common to all benchmarks):
        min_qubits: smallest circuit width (default 2)
        max_qubits: largest circuit width (default 8)
        skip_qubits: increment between widths (default 1)
        max_circuits: max circuits per qubit group (default 3)
        method: algorithm method (default 1)

    App-specific args:
        use_midcircuit_measurement: use dynamic circuits for inverse QFT (default False)
        input_value: fixed input for all circuits; None = random (default None)
        api: programming API; None = use set_api() value (default None)

    Returns (all_qcs, circuit_metrics) — nested circuit dict and creation metrics.
    """

    # Load the API-specific circuit kernel for this benchmark (e.g. qiskit or cudaq)
    kernel = get_kernel("qft_kernel", api=api)

    max_qubits = max(2, max_qubits)
    min_qubits = min(max(2, min_qubits), max_qubits)
    skip_qubits = max(1, skip_qubits)

    # Build circuits at each qubit width, with max_circuits random inputs per width
    all_qcs = {}
    for input_size in range(min_qubits, max_qubits + 1, skip_qubits):

        np.random.seed(0)
        num_qubits = input_size

        # Compute how many circuits to create.
        if method == 1 or method == 2:
            num_circuits = min(2 ** (input_size), max_circuits)
        elif method == 3:
            num_circuits = min(input_size, max_circuits)
        else:
            sys.exit("Invalid QFT method")

        # Select unique random secret integers as circuit inputs. For method 3,
        # valid domain is 1..n.
        if method == 3:
            if input_size <= max_circuits:
                s_range = list(range(1, input_size + 1))
            else:
                s_range = np.random.choice(
                    np.arange(1, input_size + 1),
                    size=num_circuits,
                    replace=False,
                ).tolist()
        else:
            if 2**(input_size) <= max_circuits:
                s_range = list(range(num_circuits))
            else:
                s_range = np.random.randint(
                    1, 2**(input_size), num_circuits + 2
                )
                s_range = list(dict.fromkeys(s_range))[0:max_circuits]

        print(f"************\nCreating [{num_circuits}] circuits with num_qubits = {num_qubits}")
        all_qcs[str(num_qubits)] = {}

        if (
            method == 3
            and input_value is not None
            and not 1 <= int(input_value) <= num_qubits
        ):
            raise ValueError(
                "QFT method 3 input_value must be between 1 and "
                f"num_qubits ({num_qubits}), got {input_value}"
            )

        # Create each circuit with a different input value and store in the dict
        for repetition_index, s_int in enumerate(s_range):
            s_int = int(s_int)
            if input_value is not None:
                s_int = input_value

            circuit_id = f"{s_int}:{repetition_index}" if input_value is not None else s_int
            bitset = str_to_ivec(input_size, s_int)
            if verbose: print(f"... s_int={s_int} bitset={bitset}")

            ts = time.time()
            qc = kernel.QuantumFourierTransform(num_qubits, s_int, bitset, method, use_midcircuit_measurement)
            metrics.store_metric(input_size, circuit_id, 'create_time', time.time()-ts)

            all_qcs[str(num_qubits)][str(circuit_id)] = qc

    return all_qcs, metrics.circuit_metrics


############### Result Analysis (used by run_circuits)

def analyze_and_print_result(qc, result, num_qubits, num_shots, s_int=None, method=None):
    """Compare measured results against expected distribution and compute fidelity."""
    secret_int = s_int
    counts = result.get_counts(qc)
    if verbose: print(f"For secret int {secret_int} measured: {counts}")

    if method == 1:
        secret_int_plus_one = (secret_int + 1) % (2 ** num_qubits)
        key = format(secret_int_plus_one, f"0{num_qubits}b")
        correct_dist = {key: 1.0}
    elif method == 2:
        key = format(secret_int, f"0{num_qubits}b")
        correct_dist = {key: 1.0}
    elif method == 3:
        correct_dist = expected_dist(num_qubits, secret_int, counts)

    fidelity = metrics.polarization_fidelity(counts, correct_dist)
    if verbose: print(f"... fidelity: {fidelity}")
    return counts, fidelity

def expected_dist(num_qubits, secret_int, counts):
    """Compute the expected measurement distribution for method 3 (partial superposition)."""
    if not 1 <= secret_int <= num_qubits:
        raise ValueError(
            "QFT method 3 secret_int must be between 1 and "
            f"num_qubits ({num_qubits}), got {secret_int}"
        )
    dist = {}
    s = num_qubits - secret_int
    for key in counts.keys():
        if key[(num_qubits-secret_int):] == ''.zfill(secret_int):
            dist[key] = 1/(2**s)
    return dist

def str_to_ivec(input_size: int, s_int: int):
    """Convert an integer to a list of bits (LSB first)."""
    s = ('{0:0' + str(input_size) + 'b}').format(s_int)
    bitset = []
    for i in range(input_size):
        if s[input_size - 1 - i] == '1':
            bitset.append(1)
        else:
            bitset.append(0)
    return bitset


############### Run Circuits

def run_circuits(all_qcs,
    num_shots=100, method=1, max_batch_size=None,
    backend_id=None, provider_backend=None,
    hub="ibm-q", group="open", project="main",
    exec_options=None, context=None, api=None,
    parallel=False,
):
    """Execute benchmark circuits and collect metrics.

    Args:
        all_qcs: circuit dict from get_circuits()
        num_shots: measurement shots per circuit (default 100)
        method: algorithm method, for result analysis (default 1)
        max_batch_size: max circuits per batch; None = no limit (default None)
        backend_id: backend identifier (default None = qasm_simulator)
        provider_backend: provider backend instance (default None)
        hub, group, project: IBMQ credentials (defaults "ibm-q"/"open"/"main")
        exec_options: additional execution options dict (default None)
        context: context identifier for metrics (default None)
        api: programming API if not already initialized (default None)
    """
    get_kernel("qft_kernel", api=api)
    ex = qedclib.execute
    ex.verbose = verbose

    if context is None:
        context = f"{benchmark_name} ({method}) Benchmark"

    # Result handler: called for each circuit after execution completes
    def execution_handler(qc, result, input_size, circuit_id, num_shots):
        num_qubits = int(input_size)
        s_int = int(str(circuit_id).split(":")[0])
        counts, fidelity = analyze_and_print_result(qc, result, num_qubits, num_shots,
                s_int=s_int, method=method)
        metrics.store_metric(input_size, circuit_id, 'fidelity', fidelity)

    # Set up execution target and submit all circuits as a batch
    ex.init_execution(execution_handler)
    ex.set_execution_target(backend_id, provider_backend=provider_backend,
            hub=hub, group=group, project=project, exec_options=exec_options,
            context=context)

    ex.parallel_execution = parallel

    ex.compute_all_circuit_metrics(all_qcs)
    ex.submit_circuits(all_qcs, num_shots=num_shots, max_batch_size=max_batch_size)
    metrics.finalize_all_groups()

    metrics.save_app_metrics(benchmark_name, method=method)


############### Plot Results

def plot_results(
    method=1, num_shots=100, max_circuits=3,
    api=None, draw_circuits=True, plot_results=True,
):
    """Draw sample circuit and plot benchmark metrics.

    Args:
        method: algorithm method, for plot title (default 1)
        num_shots: shots, for plot subtitle (default 100)
        max_circuits: circuit reps, for plot subtitle (default 3)
        api: programming API name for plot title (default None)
        draw_circuits: draw a sample circuit diagram (default True)
        plot_results: generate metrics plots (default True)
    """
    kernel = get_kernel("qft_kernel", api=api)

    if is_leader():
        if draw_circuits:
            kernel.kernel_draw()

        if plot_results:
            options = {"method": method, "shots": num_shots, "reps": max_circuits}
            metrics.plot_metrics(
                f"Benchmark Results - {benchmark_name} ({method}) - {api_display_name(api)}",
                options=options)


############### Run (convenience)

def run(**kwargs):
    """Create circuits, execute, and plot. Accepts any arg from
    get_circuits(), run_circuits(), or plot_results()."""

    # Print the title once: with MPI only the leader prints after init()
    qedclib.qcb_mpi.init()
    print(f"{benchmark_name} ({kwargs.get('method', 1)}) Benchmark Program - {kwargs.get('api') or qedclib.get_api()}")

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
    parser = argparse.ArgumentParser(description="Quantum Fourier Transform Benchmark (v2)")
    parser.add_argument("--api", "-a", default=None, help="Programming API", type=str)
    parser.add_argument("--target", "-t", default=None, help="Target Backend", type=str)
    parser.add_argument("--backend_id", "-b", default=None, help="Backend Identifier", type=str)
    parser.add_argument("--num_shots", "-s", default=100, help="Number of shots", type=int)
    parser.add_argument("--num_qubits", "-n", default=0, help="Number of qubits", type=int)
    parser.add_argument("--min_qubits", "-min", default=3, help="Minimum number of qubits", type=int)
    parser.add_argument("--max_qubits", "-max", default=8, help="Maximum number of qubits", type=int)
    parser.add_argument("--skip_qubits", "-k", default=1, help="Number of qubits to skip", type=int)
    parser.add_argument("--max_circuits", "-c", default=3, help="Maximum circuit repetitions", type=int)
    parser.add_argument("--method", "-m", default=1, help="Algorithm Method", type=int)
    parser.add_argument("--input_value", "-i", default=None, help="Fixed Input Value", type=int)
    parser.add_argument("--max_batch_size", "-mbs", default=None, help="Max circuits per execution batch", type=int)
    parser.add_argument("--nonoise", "-non", action="store_true", help="Use Noiseless Simulator")
    parser.add_argument("--exec_options", "-e", default=None, help="Additional execution options to be passed to the backend", type=str)
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose")
    parser.add_argument("--use_midcircuit_measurement", "-mid", action="store_true", help="Use dynamic circuit")
    parser.add_argument("--parallel", "-pm", action="store_true", help="Enable parallel circuit execution")
    parser.add_argument("--noplot", "-nop", action="store_true", help="Do not plot results")
    parser.add_argument("--nodraw", "-nod", action="store_true", help="Do not draw circuit diagram")
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    verbose = args.verbose
    if args.num_qubits > 0: args.min_qubits = args.max_qubits = args.num_qubits

    run(min_qubits=args.min_qubits, max_qubits=args.max_qubits,
        skip_qubits=args.skip_qubits, max_circuits=args.max_circuits,
        num_shots=args.num_shots, method=args.method,
        use_midcircuit_measurement=args.use_midcircuit_measurement,
        input_value=args.input_value, backend_id=args.backend_id,
        exec_options=resolve_exec_options(args),
        api=args.api, max_batch_size=args.max_batch_size,
        parallel=args.parallel,
        draw_circuits=not args.nodraw, plot_results=not args.noplot)
