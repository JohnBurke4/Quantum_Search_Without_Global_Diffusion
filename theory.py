"""Expressions from the paper for single-target search with t_i = 1 at the intermediate stages.
Equation numbers refer to the paper."""

from math import asin, cos, floor, pi, prod, sin


def angles(sizes):
    """Returns the overlap angle theta_i of each register and recursively establishes the angles gamma_i
    (Equation 20)."""
    theta = [asin(2 ** (-size / 2)) for size in sizes]
    gamma = [theta[0]]
    for th in theta[1:]:
        gamma.append(asin(sin(2 * th) * sin(2 * gamma[-1])) / 2)
    return theta, gamma


def optimal_iterations(sizes):
    """The iteration count t_m^* at the final stage (Equation 73)."""
    _, gamma = angles(sizes)
    return floor(pi / (4 * gamma[-1]))


def success_probability(sizes, t):
    """Probability of measuring the full target after the full run with t iterations at the final stage
    (Equation 102, with its recursion written out for t_i = 1)."""
    theta, gamma = angles(sizes)
    m = len(sizes)
    correction = sum((-1) ** (m - j) * cos(2 * theta[j - 1]) / prod(2 * cos(th) ** 2 for th in theta[j - 1:m - 1])
                     for j in range(1, m))
    sign = 1 if t % 2 == 0 else -1
    t_even, t_odd = (t, t + 1) if t % 2 == 0 else (t + 1, t)
    sin_inner = sin(2 * gamma[-2]) if m > 1 else 1
    amplitude = (cos(theta[-1]) * sin(2 * t_even * gamma[-1])
                 + (sign + correction) * sin(theta[-1]) * sin_inner * cos(2 * t_odd * gamma[-1])) / cos(2 * gamma[-1])
    return prod(cos(th) ** 2 for th in theta[:-1]) * amplitude ** 2


def oracle_calls(m, t):
    """Oracle calls in the full run (Equation 77)."""
    return 2 ** (m - 1) * t + (2 ** (m - 1) - 1) // 3


def diffuser_counts(m, t):
    """Uses of the partial diffusion operator on registers 1, ..., m in the full run (Equation 82)."""
    jacobsthal = lambda j: (2 ** j - (-1) ** j) // 3
    return [2 ** (m - 1 - k) * t + jacobsthal(m - 1 - k) for k in range(1, m)] + [t]


def grover_iterations(n):
    """Iterations of Grover search on n qubits at its first success maximum."""
    return round(pi / (4 * asin(2 ** (-n / 2))) - 0.5)


def grover_success(n, k):
    """Success probability of Grover search on n qubits after k iterations."""
    return sin((2 * k + 1) * asin(2 ** (-n / 2))) ** 2
