import time

import numpy as np
from qiskit.primitives import Sampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA

from qubo_utils import (
    count_violations,
    decode_coloring,
    evaluate_qubo,
    make_graph_coloring_qubo,
    qubo_to_ising,
)

MAX_QUBITS = 15


def _build_cost_operator(h, J, n_qubits):
    terms = []

    for i in range(n_qubits):
        if abs(h[i]) > 1e-10:
            chars = ["I"] * n_qubits
            chars[n_qubits - 1 - i] = "Z"
            terms.append(("".join(chars), float(h[i])))

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if abs(J[i, j]) > 1e-10:
                chars = ["I"] * n_qubits
                chars[n_qubits - 1 - i] = "Z"
                chars[n_qubits - 1 - j] = "Z"
                terms.append(("".join(chars), float(J[i, j])))

    if not terms:
        terms = [("I" * n_qubits, 0.0)]

    return SparsePauliOp.from_list(terms)


def _reduce_qubo_by_fixed_vars(Q, offset, fixed_vars):
    n = Q.shape[0]
    fixed = {int(i): int(v) for i, v in fixed_vars.items()}

    free_indices = [i for i in range(n) if i not in fixed]
    index_map = {old: new for new, old in enumerate(free_indices)}

    q_reduced = np.zeros((len(free_indices), len(free_indices)), dtype=float)
    offset_reduced = float(offset)

    # Diagonal terms: Q[i, i] * x_i
    for i in range(n):
        coeff = Q[i, i]
        if abs(coeff) <= 1e-12:
            continue

        if i in fixed:
            offset_reduced += coeff * fixed[i]
        else:
            ii = index_map[i]
            q_reduced[ii, ii] += coeff

    # Upper-triangular pair terms: Q[i, j] * x_i * x_j for i < j
    for i in range(n):
        for j in range(i + 1, n):
            coeff = Q[i, j]
            if abs(coeff) <= 1e-12:
                continue

            i_fixed = i in fixed
            j_fixed = j in fixed

            if not i_fixed and not j_fixed:
                ii = index_map[i]
                jj = index_map[j]
                q_reduced[ii, jj] += coeff
            elif i_fixed and j_fixed:
                offset_reduced += coeff * fixed[i] * fixed[j]
            elif i_fixed:
                jj = index_map[j]
                q_reduced[jj, jj] += coeff * fixed[i]
            else:
                ii = index_map[i]
                q_reduced[ii, ii] += coeff * fixed[j]

    return q_reduced, offset_reduced, free_indices


def solve_qaoa(
    G,
    num_colors,
    A=2.0,
    B=1.0,
    reps=2,
    max_qubits=MAX_QUBITS,
    optimizer_maxiter=120,
    symmetry_break=True,
):
    Q, qubo_offset, N = make_graph_coloring_qubo(G, num_colors, A=A, B=B)

    fixed_vars = {}
    if symmetry_break and G.number_of_nodes() > 0 and num_colors > 0:
        # Break global color-permutation symmetry by fixing the first vertex to color 0.
        fixed_vars[0] = 1
        for c in range(1, num_colors):
            fixed_vars[c] = 0

    if fixed_vars:
        Q_eff, qubo_offset_eff, free_indices = _reduce_qubo_by_fixed_vars(
            Q, qubo_offset, fixed_vars
        )
    else:
        Q_eff = Q
        qubo_offset_eff = qubo_offset
        free_indices = list(range(N))

    N_eff = Q_eff.shape[0]

    if N_eff > max_qubits:
        return {
            "best_x": None,
            "best_energy": None,
            "coloring": None,
            "num_violations": None,
            "valid": False,
            "runtime": None,
            "history": [],
            "method": "QAOA",
            "skipped": True,
            "skip_reason": (
                f"{N_eff} qubits needed after symmetry reduction "
                f"({N} original) > {max_qubits} limit"
            ),
        }

    if N_eff == 0:
        best_x = np.zeros(N, dtype=int)
        for idx, val in fixed_vars.items():
            best_x[idx] = int(val)

        best_energy = evaluate_qubo(Q, best_x, qubo_offset)
        n_vertices = G.number_of_nodes()
        violations = count_violations(G, best_x, n_vertices, num_colors)
        coloring = decode_coloring(best_x, n_vertices, num_colors)

        return {
            "best_x": best_x,
            "best_energy": best_energy,
            "coloring": coloring,
            "num_violations": violations,
            "valid": violations == 0,
            "runtime": 0.0,
            "history": [],
            "method": "QAOA",
            "skipped": False,
            "eigenvalue": None,
            "effective_qubits": 0,
            "qubits_reduced": N,
        }

    h, J, _ = qubo_to_ising(Q_eff, qubo_offset_eff)
    cost_op = _build_cost_operator(h, J, N_eff)

    t0 = time.time()
    qaoa = QAOA(
        sampler=Sampler(), optimizer=COBYLA(maxiter=optimizer_maxiter), reps=reps
    )
    result = qaoa.compute_minimum_eigenvalue(cost_op)
    runtime = time.time() - t0

    bitstring = result.best_measurement["bitstring"]
    # Qiskit convention: rightmost character = qubit 0
    best_x_eff = np.array(
        [int(bitstring[N_eff - 1 - i]) for i in range(N_eff)], dtype=int
    )

    best_x = np.zeros(N, dtype=int)
    for idx, val in fixed_vars.items():
        best_x[idx] = int(val)
    for local_idx, original_idx in enumerate(free_indices):
        best_x[original_idx] = best_x_eff[local_idx]

    best_energy = evaluate_qubo(Q, best_x, qubo_offset)

    n_vertices = G.number_of_nodes()
    violations = count_violations(G, best_x, n_vertices, num_colors)
    coloring = decode_coloring(best_x, n_vertices, num_colors)

    return {
        "best_x": best_x,
        "best_energy": best_energy,
        "coloring": coloring,
        "num_violations": violations,
        "valid": violations == 0,
        "runtime": runtime,
        "history": [],
        "method": "QAOA",
        "skipped": False,
        "eigenvalue": float(np.real(result.eigenvalue)),
        "effective_qubits": N_eff,
        "qubits_reduced": N - N_eff,
    }
