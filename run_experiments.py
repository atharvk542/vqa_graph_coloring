import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import networkx as nx
import numpy as np

from qubo_utils import get_test_graphs
from solver_qaoa import solve_qaoa
from solver_quantum_inspired import solve_simulated_bifurcation
from solver_sa import solve_sa

warnings.filterwarnings("ignore")

COLORS = {
    "Simulated Annealing": "#4C72B0",
    "Simulated Bifurcation": "#C44E52",
    "QAOA": "#55A868",
}
SHORT = {
    "Simulated Annealing": "SA",
    "Simulated Bifurcation": "SB",
    "QAOA": "QAOA",
}


def run_named_graphs():
    graphs = get_test_graphs()
    results = {}

    for name, (G, k) in graphs.items():
        print(
            f"\n  [{name}]  |V|={G.number_of_nodes()}  |E|={G.number_of_edges()}  k={k}"
        )
        entry = {}

        print("    SA  ...", end=" ", flush=True)
        entry["Simulated Annealing"] = solve_sa(G, k, n_steps=15000, seed=0)
        print(
            f"violations={entry['Simulated Annealing']['num_violations']}  "
            f"t={entry['Simulated Annealing']['runtime']:.2f}s"
        )

        print("    SB  ...", end=" ", flush=True)
        entry["Simulated Bifurcation"] = solve_simulated_bifurcation(
            G, k, n_steps=3000, n_restarts=5, seed=0
        )
        print(
            f"violations={entry['Simulated Bifurcation']['num_violations']}  "
            f"t={entry['Simulated Bifurcation']['runtime']:.2f}s"
        )

        print("    QAOA...", end=" ", flush=True)
        entry["QAOA"] = solve_qaoa(G, k, reps=2)
        if entry["QAOA"]["skipped"]:
            print(f"skipped ({entry['QAOA']['skip_reason']})")
        else:
            q_eff = entry["QAOA"].get("effective_qubits")
            q_red = entry["QAOA"].get("qubits_reduced", 0)
            q_info = f"  q={q_eff} (-{q_red})" if q_eff is not None else ""
            print(
                f"violations={entry['QAOA']['num_violations']}  "
                f"t={entry['QAOA']['runtime']:.2f}s"
                f"{q_info}"
            )

        results[name] = entry

    return results


def run_density_experiment(n_vertices=5, num_colors=3, n_seeds=8):
    densities = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    sa_violations = []
    sb_violations = []

    print("\n  Density experiment (SA vs SB)...")
    for p in densities:
        sa_v, sb_v = [], []
        for seed in range(n_seeds):
            G = nx.erdos_renyi_graph(n_vertices, p, seed=seed * 13 + 7)
            if G.number_of_edges() == 0:
                G.add_edge(0, 1)

            r_sa = solve_sa(G, num_colors, n_steps=10000, seed=seed)
            r_sb = solve_simulated_bifurcation(
                G, num_colors, n_steps=2000, n_restarts=3, seed=seed
            )

            sa_v.append(r_sa["num_violations"])
            sb_v.append(r_sb["num_violations"])

        sa_violations.append(np.mean(sa_v))
        sb_violations.append(np.mean(sb_v))
        print(f"    p={p:.1f}  SA={np.mean(sa_v):.2f}  SB={np.mean(sb_v):.2f}")

    return densities, sa_violations, sb_violations


def plot_violations(results, save_path="violations.png"):
    graph_names = list(results.keys())
    methods = ["Simulated Annealing", "Simulated Bifurcation", "QAOA"]
    n_graphs = len(graph_names)
    width = 0.25
    x = np.arange(n_graphs)

    fig, ax = plt.subplots(figsize=(max(10, n_graphs * 1.5), 5))

    for j, method in enumerate(methods):
        values = []
        for name in graph_names:
            r = results[name].get(method, {})
            v = r.get("num_violations")
            values.append(v if v is not None else np.nan)

        offset = (j - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=SHORT[method],
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )

        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    str(int(val)),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.1,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color="gray",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(graph_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Constraint Violations", fontsize=11)
    ax.set_title(
        "Solution Quality by Method and Graph Instance", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {save_path}")


def plot_runtimes(results, save_path="runtimes.png"):
    graph_names = list(results.keys())
    methods = ["Simulated Annealing", "Simulated Bifurcation", "QAOA"]
    width = 0.25
    x = np.arange(len(graph_names))

    fig, ax = plt.subplots(figsize=(max(10, len(graph_names) * 1.5), 5))

    for j, method in enumerate(methods):
        values = []
        for name in graph_names:
            r = results[name].get(method, {})
            t = r.get("runtime")
            values.append(t if t is not None else np.nan)

        offset = (j - 1) * width
        ax.bar(
            x + offset,
            values,
            width,
            label=SHORT[method],
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(graph_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Runtime (seconds)", fontsize=11)
    ax.set_title("Runtime by Method and Graph Instance", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_convergence(results, save_path="convergence.png"):
    instances_to_show = ["Petersen", "Wheel 6", "Cycle 5"]
    instances_to_show = [g for g in instances_to_show if g in results][:2]

    if not instances_to_show:
        instances_to_show = list(results.keys())[:2]

    fig, axes = plt.subplots(
        1, len(instances_to_show), figsize=(7 * len(instances_to_show), 4), sharey=False
    )
    if len(instances_to_show) == 1:
        axes = [axes]

    for ax, name in zip(axes, instances_to_show):
        for method in ["Simulated Annealing", "Simulated Bifurcation"]:
            history = results[name].get(method, {}).get("history", [])
            if history:
                iters = np.linspace(0, 100, len(history))
                ax.plot(
                    iters,
                    history,
                    label=SHORT[method],
                    color=COLORS[method],
                    linewidth=1.8,
                )

        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Progress (%)", fontsize=10)
        ax.set_ylabel("Best QUBO Energy", fontsize=10)
        ax.legend(fontsize=9)
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    fig.suptitle(
        "Energy Convergence (SA vs Simulated Bifurcation)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_density(
    densities, sa_violations, sb_violations, save_path="density_scaling.png"
):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        densities,
        sa_violations,
        "o-",
        color=COLORS["Simulated Annealing"],
        linewidth=2,
        markersize=6,
        label="SA",
    )
    ax.plot(
        densities,
        sb_violations,
        "s-",
        color=COLORS["Simulated Bifurcation"],
        linewidth=2,
        markersize=6,
        label="SB",
    )

    ax.fill_between(densities, sa_violations, sb_violations, alpha=0.12, color="gray")

    ax.set_xlabel("Edge Probability (p)", fontsize=11)
    ax.set_ylabel("Avg. Violations (over 8 random graphs)", fontsize=11)
    ax.set_title(
        "Solution Quality vs Graph Density (n=5, k=3)", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_xlim(min(densities) - 0.05, max(densities) + 0.05)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def _method_coloring_node_colors(G, coloring, num_colors):
    palette = plt.cm.get_cmap("tab10", max(3, num_colors))
    colors = []
    for node in G.nodes():
        if coloring is None or node not in coloring:
            colors.append("#BDBDBD")
        else:
            colors.append(palette(int(coloring[node]) % max(3, num_colors)))
    return colors


def plot_graph_colorings(results, save_dir="graph_colorings"):
    graphs = get_test_graphs()
    methods = ["Simulated Annealing", "Simulated Bifurcation", "QAOA"]
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in results:
        if name not in graphs:
            continue

        G, k = graphs[name]
        fig, axes = plt.subplots(1, len(methods), figsize=(5.5 * len(methods), 5.5))
        if len(methods) == 1:
            axes = [axes]

        pos = nx.spring_layout(G, seed=11)
        for ax, method in zip(axes, methods):
            r = results[name].get(method, {})
            coloring = r.get("coloring")
            violations = r.get("num_violations")

            node_colors = _method_coloring_node_colors(G, coloring, k)
            nx.draw_networkx_edges(
                G, pos, ax=ax, width=1.7, alpha=0.9, edge_color="#666"
            )
            nx.draw_networkx_nodes(
                G,
                pos,
                ax=ax,
                node_color=node_colors,
                node_size=700,
                linewidths=1.2,
                edgecolors="black",
            )
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight="bold")

            method_short = SHORT.get(method, method)
            if r.get("skipped"):
                subtitle = f"{method_short} | skipped"
            else:
                validity = "valid" if r.get("valid") else "invalid"
                subtitle = f"{method_short} | violations={violations} | {validity}"

            ax.set_title(subtitle, fontsize=10, fontweight="bold")
            ax.set_axis_off()

        fig.suptitle(f"{name} (k={k})", fontsize=14, fontweight="bold")
        plt.tight_layout()

        safe_name = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
        save_path = out_dir / f"{safe_name}_coloring.png"
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def main():
    print("=" * 60)
    print("  EXPERIMENT 1: Named Graph Instances")
    print("=" * 60)
    named_results = run_named_graphs()

    print("\n" + "=" * 60)
    print("  EXPERIMENT 2: Density Scaling (SA vs SB)")
    print("=" * 60)
    densities, sa_v, sb_v = run_density_experiment()

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for name, entry in named_results.items():
        print(f"\n  {name}")
        for method, r in entry.items():
            v = r.get("num_violations")
            t = r.get("runtime")
            if r.get("skipped"):
                print(f"    {SHORT[method]:<6}  skipped  ({r.get('skip_reason', '')})")
            else:
                valid_str = "✓" if r.get("valid") else "✗"
                t_str = f"{t:.2f}s" if t is not None else "N/A"
                print(
                    f"    {SHORT[method]:<6}  violations={v}  {valid_str}  runtime={t_str}"
                )

    print("\n\n  Generating plots...")
    plot_violations(named_results)
    plot_runtimes(named_results)
    plot_convergence(named_results)
    plot_density(densities, sa_v, sb_v)
    plot_graph_colorings(named_results)
    print("\n  Done. All plots saved.")


if __name__ == "__main__":
    main()
