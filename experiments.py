"""Produces the information in the figures, which is stored in the data folder."""

import csv
import json
from math import isqrt
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from search import diffuser, gate_sequence, register_qubits, search_circuit
from theory import grover_iterations, optimal_iterations

DATA = Path(__file__).parent / "data"

PARTITIONS_N18 = ([6, 6, 6], [9, 9])
SHOTS = 100_000
SIMULATOR_SEED = 20261026

N_RANGE = range(20, 257)
STAGE_SIZE = {
    "s=n/4": lambda n: n // 4 if n % 4 == 0 else None,
    "s=ceil(sqrt n)": lambda n: isqrt(n - 1) + 1,
    "s=7": lambda n: 7,
    "s=ceil(log2 n)": lambda n: (n - 1).bit_length(),
}

# S1: no ancillae, S2: idle qubits as dirty ancillae, S3: two clean ancillae
SCENARIOS = ("S1", "S2", "S3")


def partition(strategy, n):
    """Partitions the n qubits into registers of equal size. Returns None if n does not divide equally."""
    s = STAGE_SIZE[strategy](n)
    return [s] * (n // s) if s and n % s == 0 else None


def simulate(sizes):
    circuit = search_circuit(sizes, optimal_iterations(sizes), measure=True)
    simulator = AerSimulator(method="statevector", seed_simulator=SIMULATOR_SEED)
    compiled = transpile(circuit, simulator, optimization_level=0)
    return simulator.run(compiled, shots=SHOTS, seed_simulator=SIMULATOR_SEED).result().get_counts()


def compile(qc, ancilla_free):
    if ancilla_free:
        qc = qc.decompose(reps=5)
    return transpile(qc, basis_gates=["u", "cx"], optimization_level=3, seed_transpiler=11)


def diffusion_depth(scenario, sizes, t):
    """Calculates the depth of the diffusion operators for the 18-qubit search in Figure 3, with each
    oracle call replaced by a barrier to preserve the layout."""
    n = sum(sizes)
    qubits = register_qubits(sizes)
    qc = QuantumCircuit(n + (2 if scenario == "S3" else 0))
    qc.h(range(n))
    for k in gate_sequence(len(sizes), t):
        qc.barrier()
        qc.append(diffuser(sizes[k - 1]), qubits[k])
    return compile(qc, scenario == "S1" or (scenario == "S2" and len(sizes) == 1)).depth()


def diffuser_cost(n, q):
    """Calculates the depth and CX count of one diffusion operator on q of n qubits with two clean
    ancillae, for Figure 5."""
    qc = QuantumCircuit(n + 2)
    qc.append(diffuser(q), range(q))
    compiled = compile(qc, False)
    return compiled.depth(), compiled.count_ops()["cx"]


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)

    counts = {str(sizes): simulate(sizes) for sizes in PARTITIONS_N18}
    (DATA / "counts_n18.json").write_text(json.dumps(counts, indent=1))

    with open(DATA / "depth_n18.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "registers", "depth"])
        for scenario in SCENARIOS:
            for sizes in PARTITIONS_N18:
                writer.writerow([scenario, sizes, diffusion_depth(scenario, sizes, optimal_iterations(sizes))])
            writer.writerow([scenario, [18], diffusion_depth(scenario, [18], grover_iterations(18))])

    operators = set()
    for strategy in STAGE_SIZE:
        for n in N_RANGE:
            if sizes := partition(strategy, n):
                operators |= {(n, sizes[0]), (n, n)}
    with open(DATA / "diffuser_costs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "q", "depth", "cx"])
        for n, q in sorted(operators):
            writer.writerow([n, q, *diffuser_cost(n, q)])
