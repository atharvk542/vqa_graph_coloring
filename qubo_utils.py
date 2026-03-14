import numpy as np
import networkx as nx


def make_graph_coloring_qubo(G, num_colors, A=2.0, B=1.0):
    vertices = list(G.nodes())
    n = len(vertices)
    k = num_colors
    N = n * k
    v_idx = {v: i for i, v in enumerate(vertices)}

    Q = np.zeros((N, N))
    offset = 0.0

    for v in vertices:
        i = v_idx[v]
        offset += A
        for c in range(k):
            Q[i*k+c, i*k+c] -= A
            for c2 in range(c+1, k):
                Q[i*k+c, i*k+c2] += 2*A

    for u, v in G.edges():
        iu, iv = v_idx[u], v_idx[v]
        for c in range(k):
            r, s = sorted([iu*k+c, iv*k+c])
            Q[r, s] += B

    return Q, offset, N


def evaluate_qubo(Q, x, offset=0.0):
    return float(x @ Q @ x) + offset


def qubo_to_ising(Q, qubo_offset=0.0):
    N = Q.shape[0]
    diag_Q = np.diag(Q)
    Q_upper = np.triu(Q, 1)

    row_sums = Q_upper.sum(axis=1)
    col_sums = Q_upper.sum(axis=0)

    h = -diag_Q / 2.0 - (row_sums + col_sums) / 4.0
    J = Q_upper / 4.0
    const = qubo_offset + diag_Q.sum() / 2.0 + Q_upper.sum() / 4.0

    return h, J, const


def evaluate_ising(h, J, z, const=0.0):
    return float(h @ z + z @ J @ z) + const


def spins_to_bits(z):
    bits = np.where(np.array(z) >= 0, 0, 1)
    return bits.astype(int)


def count_violations(G, x_binary, num_vertices, num_colors):
    k = num_colors
    vertices = list(G.nodes())
    v_idx = {v: i for i, v in enumerate(vertices)}

    violations = 0
    for v in range(num_vertices):
        if int(np.sum(x_binary[v*k: v*k+k])) != 1:
            violations += 1

    for u, v in G.edges():
        iu, iv = v_idx[u], v_idx[v]
        for c in range(k):
            if x_binary[iu*k+c] == 1 and x_binary[iv*k+c] == 1:
                violations += 1

    return violations


def decode_coloring(x_binary, num_vertices, num_colors):
    k = num_colors
    coloring = {}
    for v in range(num_vertices):
        seg = x_binary[v*k: v*k+k]
        on = np.where(np.array(seg) == 1)[0]
        if len(on) != 1:
            return None
        coloring[v] = int(on[0])
    return coloring


def get_test_graphs():
    graphs = {}
    graphs["Cycle 4"] = (nx.cycle_graph(4), 3)
    graphs["Cycle 5"] = (nx.cycle_graph(5), 3)
    graphs["Wheel 6"] = (nx.wheel_graph(6), 4)
    graphs["Petersen"] = (nx.petersen_graph(), 3)
    for p, label in [(0.3, "Random 6 (p=0.3)"), (0.5, "Random 6 (p=0.5)"), (0.7, "Random 6 (p=0.7)")]:
        G = nx.erdos_renyi_graph(6, p, seed=42)
        if not nx.is_connected(G):
            G = nx.erdos_renyi_graph(6, p, seed=7)
        graphs[label] = (G, 3)
    return graphs