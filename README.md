# Quantum Search without Global Diffusion

Code for "Quantum Search without Global Diffusion" by John Burke and Ciaran Mc Goldrick,
accepted in Quantum ([arXiv:2604.15435](https://arxiv.org/abs/2604.15435)).

| File | Contents |
|---|---|
| `search.py` | Qiskit circuits implementing the search algorithm. |
| `theory.py` | Analytically establishes the success probability, the number of oracle calls, and the number of uses of each partial diffusion operator. |
| `experiments.py` | Produces the information in the figures, which is stored in `data/`. |
| `figures.py` | Draws Figures 3, 4 and 5 from `data/`. |

```
pip install -r requirements.txt
python experiments.py
python figures.py
```

Example:

```python
from search import search_circuit
from theory import optimal_iterations, success_probability

sizes = [6, 6, 6]
t = optimal_iterations(sizes)           # 102
print(success_probability(sizes, t))    # 0.9539
circuit = search_circuit(sizes, t, target="1" * 18, measure=True)
```

The 18-qubit depths are measured by transpiling the full circuit with each oracle call replaced by
a barrier. For 20 to 256 qubits, each diffusion operator is transpiled once and multiplied by the
number of times it is used. All circuits are transpiled to `{u, cx}` on a fully connected topology
at optimisation level 3. The results in the paper used Python 3.13, Qiskit 2.6.1 and Qiskit Aer
0.18.0.

```
@article{burke2026quantum,
  title  = {Quantum Search without Global Diffusion},
  author = {Burke, John and Mc Goldrick, Ciaran},
  year   = {2026},
  eprint = {2604.15435},
  archivePrefix = {arXiv}
}
```
