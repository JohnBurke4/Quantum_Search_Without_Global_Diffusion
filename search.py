"""Qiskit circuits for quantum search with partial diffusion operators."""

from qiskit import QuantumCircuit

ORACLE = 0


def w_reflection(k):
    """Returns the gates of the reflection W_k as numbers in the order they are applied, with t_i = 1.
    A 0 is an oracle call and a j is the partial diffusion operator on register j."""
    if k == 0:
        return [ORACLE]
    inner = w_reflection(k - 1)
    return [k] + inner + [k] + inner + [k]


def gate_sequence(m, t):
    """Returns the full run for m registers. This is t iterations at the final stage, followed by one
    inverse iterate for each of the lower registers m-1, ..., 1. The gate cancellations are found by
    brute force, although they follow the theory in the paper. Each gap between successive oracle calls
    then contains exactly one partial diffusion operator. The list gives the register it is applied to
    after each oracle call."""
    gates = (w_reflection(m - 1) + [m]) * t
    for k in range(m - 1, 0, -1):
        gates += [k] + w_reflection(k - 1)

    steps = [set()]
    for gate in gates:
        if gate != ORACLE:
            steps[-1] ^= {gate}
        elif steps[-1] or len(steps) == 1:
            steps.append(set())
        else:
            steps.pop()
    steps = steps[1:]
    if not steps[-1]:
        steps.pop()
    return [register for step in steps for register in step]


def register_qubits(sizes):
    """The qubits of registers 1, ..., m."""
    starts = [sum(sizes[:k]) for k in range(len(sizes))]
    return {k + 1: range(start, start + size) for k, (start, size) in enumerate(zip(starts, sizes))}


def diffuser(q):
    qc = QuantumCircuit(q, name="diffuser")
    qc.h(range(q))
    qc.x(range(q))
    if q == 1:
        qc.z(0)
    else:
        qc.h(q - 1)
        qc.mcx(list(range(q - 1)), q - 1)
        qc.h(q - 1)
    qc.x(range(q))
    qc.h(range(q))
    return qc


def oracle(target):
    n = len(target)
    zeros = [i for i, bit in enumerate(reversed(target)) if bit == "0"]
    qc = QuantumCircuit(n, name="oracle")
    if zeros:
        qc.x(zeros)
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    if zeros:
        qc.x(zeros)
    return qc


def search_circuit(sizes, t, target=None, measure=False):
    """Circuit of the full run for registers of the given sizes with t iterations at the final stage."""
    n = sum(sizes)
    target = target or "1" * n
    qubits = register_qubits(sizes)
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(range(n))
    for k in gate_sequence(len(sizes), t):
        qc.append(oracle(target).to_gate(), range(n))
        qc.append(diffuser(sizes[k - 1]).to_gate(), qubits[k])
    if measure:
        qc.measure(range(n), range(n))
    return qc
