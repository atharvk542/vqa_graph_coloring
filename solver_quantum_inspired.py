import time
import numpy as np
from qubo_utils import (
    make_graph_coloring_qubo,
    qubo_to_ising,
    evaluate_ising,
    spins_to_bits,
    count_violations,
    decode_coloring,
)


def solve_simulated_bifurcation(
    G,
    num_colors,
    A=2.0,
    B=1.0,
    n_steps=3000,
    dt=0.1,
    a0=1.0,
    c0=0.5,
    n_restarts=5,
    seed=None,
):
    rng = np.random.default_rng(seed)
    Q, qubo_offset, N = make_graph_coloring_qubo(G, num_colors, A=A, B=B)
    h, J, ising_const = qubo_to_ising(Q, qubo_offset)
    J_sym = J + J.T

    global_best_z = None
    global_best_energy = np.inf
    global_history = []
    record_every = max(1, n_steps // 300)

    t0 = time.time()

    for restart in range(n_restarts):
        y = rng.uniform(-0.5, 0.5, size=N)
        x_mom = np.zeros(N)

        z = np.sign(y)
        z[z == 0] = 1.0
        energy = evaluate_ising(h, J, z, ising_const)
        run_best_z = z.copy()
        run_best_energy = energy
        run_history = [energy]

        for step in range(n_steps):
            a = a0 * step / n_steps
            force = -(h + J_sym @ y)
            x_mom += dt * (-(1.0 - a) * y + c0 * force)
            y += dt * x_mom

            mask = np.abs(y) > 1.0
            y[mask] = np.sign(y[mask])
            x_mom[mask] = 0.0

            z = np.sign(y)
            z[z == 0] = 1.0
            energy = evaluate_ising(h, J, z, ising_const)

            if energy < run_best_energy:
                run_best_energy = energy
                run_best_z = z.copy()

            if step % record_every == 0:
                run_history.append(run_best_energy)

        if run_best_energy < global_best_energy:
            global_best_energy = run_best_energy
            global_best_z = run_best_z.copy()
            global_history = run_history

    runtime = time.time() - t0

    best_x = spins_to_bits(global_best_z)
    n_vertices = G.number_of_nodes()
    violations = count_violations(G, best_x, n_vertices, num_colors)
    coloring = decode_coloring(best_x, n_vertices, num_colors)

    return {
        "best_x": best_x,
        "best_energy": global_best_energy,
        "coloring": coloring,
        "num_violations": violations,
        "valid": violations == 0,
        "runtime": runtime,
        "history": global_history,
        "method": "Simulated Bifurcation",
    }
