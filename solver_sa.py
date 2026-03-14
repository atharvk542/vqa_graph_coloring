import time
import numpy as np
from qubo_utils import (
    make_graph_coloring_qubo,
    evaluate_qubo,
    count_violations,
    decode_coloring,
)


def solve_sa(
    G, num_colors, A=2.0, B=1.0, T_start=5.0, T_end=0.01, n_steps=10000, seed=None
):
    rng = np.random.default_rng(seed)
    Q, offset, N = make_graph_coloring_qubo(G, num_colors, A=A, B=B)

    diag_Q = np.diag(Q).copy()
    Q_od = np.triu(Q, 1)
    Q_od_sym = Q_od + Q_od.T

    x = rng.integers(0, 2, size=N).astype(float)
    partial = Q_od_sym @ x
    energy = evaluate_qubo(Q, x, offset)

    best_x = x.copy()
    best_energy = energy
    history = [energy]
    record_every = max(1, n_steps // 300)

    T_schedule = np.geomspace(T_start, T_end, n_steps)

    t0 = time.time()
    for step in range(n_steps):
        T = T_schedule[step]
        i = int(rng.integers(0, N))

        dx = 1.0 - 2.0 * x[i]
        delta_E = dx * (diag_Q[i] + partial[i])

        if delta_E < 0 or rng.random() < np.exp(-delta_E / T):
            x[i] = 1.0 - x[i]
            partial += Q_od_sym[:, i] * dx
            energy += delta_E

            if energy < best_energy:
                best_energy = energy
                best_x = x.copy()

        if step % record_every == 0:
            history.append(best_energy)

    runtime = time.time() - t0

    best_x_int = best_x.astype(int)
    n_vertices = G.number_of_nodes()
    violations = count_violations(G, best_x_int, n_vertices, num_colors)
    coloring = decode_coloring(best_x_int, n_vertices, num_colors)

    return {
        "best_x": best_x_int,
        "best_energy": best_energy,
        "coloring": coloring,
        "num_violations": violations,
        "valid": violations == 0,
        "runtime": runtime,
        "history": history,
        "method": "Simulated Annealing",
    }
