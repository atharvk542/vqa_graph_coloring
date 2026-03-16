graph coloring with classical + quantum-inspired + qaoa solvers

this repo compares 3 optimization methods on graph coloring cast as a QUBO.

goal in one line:
for a graph $G=(V,E)$ and fixed number of colors $k$, assign exactly one color to each vertex, while making sure adjacent vertices do not share a color.

problem formulation used here (one-hot encoding):
- binary variable $x_{v,c}\in\{0,1\}$ means vertex $v$ uses color $c$
- total binary variables: $N=|V|\cdot k$
- minimized energy:
  $E(x)=A\sum_{v\in V}(1-\sum_{c=0}^{k-1}x_{v,c})^2 + B\sum_{(u,v)\in E}\sum_{c=0}^{k-1}x_{u,c}x_{v,c}$
- first term enforces exactly one color per vertex, second penalizes color conflicts on edges

in practice, lower energy usually means fewer violations, but this code reports violations directly as the main quality metric.

files (quick map):
- qubo_utils.py: builds the graph-coloring QUBO, converts QUBO<->Ising terms, evaluates energies, decodes colorings, counts violations, defines test graphs
- solver_sa.py: simulated annealing baseline
- solver_quantum_inspired.py: simulated bifurcation (quantum-inspired dynamics)
- solver_qaoa.py: QAOA (Qiskit), including qubit reduction via symmetry breaking
- run_experiments.py: runs experiments and saves plots

3 methods used:

1) simulated annealing (SA)
- random bit-flip proposals on the QUBO binary vector
- geometric temperature schedule from T_start to T_end
- accepts uphill moves with Boltzmann probability
- keeps best-so-far assignment and a convergence history

2) simulated bifurcation (SB)
- converts QUBO to Ising and evolves continuous variables + momentum
- uses restarts and keeps the best restart
- turns continuous state back into spins/bits and decodes coloring
- also stores a convergence history

3) QAOA (Qiskit)
- builds a sparse Ising cost operator from QUBO
- optimizes circuit parameters with COBYLA
- currently uses a qubit cap (default 15)
- includes symmetry breaking: fixes one vertex to a reference color to remove color-permutation redundancy
  this reduces effective QAOA size by roughly $k$ qubits (from $|V|k$ to $(|V|-1)k$ in typical cases)
- reports effective_qubits and qubits_reduced in results

experiments currently run by run_experiments.py:

experiment 1: named graph instances
- Cycle 4 (k=3)
- Cycle 5 (k=3)
- Wheel 6 (k=4)
- Petersen (k=3)
- Random 6 (p=0.3), Random 6 (p=0.5), Random 6 (p=0.7), each with k=3
- each instance runs SA, SB, and QAOA (unless QAOA is skipped due to qubit limit)

experiment 2: density scaling (SA vs SB)
- Erdős-Rényi graphs with n=5, k=3
- densities p in [0.2, 0.3, ..., 0.8]
- 8 random seeds per density
- compares average violations for SA and SB

plots and outputs generated:
- violations.png
  bar chart of constraint violations per graph and method
- runtimes.png
  bar chart of runtime per graph and method
- convergence.png
  convergence traces (best energy vs progress) for SA and SB on selected instances
- density_scaling.png
  average violations vs graph density (SA vs SB)
- graph_colorings/*.png
  per-graph side-by-side node-color visualizations for SA, SB, QAOA
  gray nodes indicate missing/invalid coloring (for example if skipped or infeasible decode)

how to run:
- install deps:
  pip install -r requirements.txt
- run all experiments:
  python run_experiments.py
- outputs are saved in the project root (plus graph_colorings/)

notes:
- QAOA can be noticeably slower than SA/SB and may still skip larger instances if effective qubits exceed the cap
- violation count is the easiest quality number to compare across methods
- for reproducibility, scripts already use fixed seeds in several places
