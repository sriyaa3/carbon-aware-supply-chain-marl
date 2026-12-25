"""
utils.py — Graph builder, metrics, console table, all plots.

Plots:
  outputs/training_curves.png      smoothed reward per episode
  outputs/eval_comparison.png      4-panel bar chart
  outputs/network_snapshot.png     graph coloured by role, disruption, inventory
  outputs/disruption_timeline.png  Gantt chart of disruption windows
"""

import os, random
from collections import defaultdict
from typing import Dict, List, Any

import numpy as np
import networkx as nx
import config


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)


# =======================================================
# Graph builder
# =======================================================

def build_supply_chain_graph(n_sup, n_dc, n_ret, rng):
    G = nx.MultiDiGraph()
    suppliers = [f"S{i}" for i in range(n_sup)]
    dcs       = [f"D{i}" for i in range(n_dc)]
    retailers = [f"R{i}" for i in range(n_ret)]

    for n in suppliers: G.add_node(n, role="supplier",  inventory=config.INITIAL_INVENTORY,
                                   demand_multiplier=1.0, node_disruption_timer=0)
    for n in dcs:       G.add_node(n, role="dc",        inventory=config.INITIAL_INVENTORY,
                                   demand_multiplier=1.0, node_disruption_timer=0)
    for n in retailers: G.add_node(n, role="retailer",  inventory=config.INITIAL_INVENTORY,
                                   demand_multiplier=1.0, demand_spike_timer=0,
                                   node_disruption_timer=0)

    def _add(u, v):
        dist = int(rng.integers(100, 1500))
        cap  = int(rng.integers(30, 100))
        for mode, ma in config.TRANSPORT_MODES.items():
            G.add_edge(u, v,
                mode=mode, distance=dist,
                cost_per_unit=round(ma["cost_factor"] * dist * 0.01, 3),
                emission_factor=ma["emission_factor"],
                capacity=cap, available=True,
                disruption_timer=0, carbon_multiplier=1.0)

    # Guaranteed connectivity
    for s in suppliers: _add(s, rng.choice(dcs))
    for d in dcs:       _add(rng.choice(suppliers), d)
    for d in dcs:       _add(d, rng.choice(retailers))
    for r in retailers: _add(rng.choice(dcs), r)
    # Extra redundancy
    for _ in range(max(n_sup, n_dc, n_ret)):
        _add(rng.choice(suppliers), rng.choice(dcs))
        _add(rng.choice(dcs), rng.choice(retailers))
    return G

def build_geo_supply_chain_graph() -> nx.MultiDiGraph:
    """
    Build supply chain graph using real South Indian city nodes (GEO_NODES)
    and actual km distances (FIXED_ROUTES). All 3 transport modes per route.
    """
    G   = nx.MultiDiGraph()
    CAP = 60
    for node_id, info in config.GEO_NODES.items():
        role = info["role"]
        G.add_node(node_id, role=role, city=info["city"],
                   lat=info["lat"], lon=info["lon"],
                   inventory=config.INITIAL_INVENTORY,
                   demand_multiplier=1.0, demand_spike_timer=0,
                   node_disruption_timer=0)
    for u, v, dist_km, is_primary, label in config.FIXED_ROUTES:
        for mode, ma in config.TRANSPORT_MODES.items():
            G.add_edge(u, v, mode=mode, distance=dist_km,
                       cost_per_unit=round(ma["cost_factor"] * dist_km * 0.01, 3),
                       emission_factor=ma["emission_factor"],
                       capacity=CAP, available=True,
                       disruption_timer=0, carbon_multiplier=1.0,
                       is_primary=is_primary, route_label=label)
    return G


def patch_baseline_obs(env, obs: dict) -> dict:
    """Inject per-mode availability flags for CostOnly/CarbonOnly agents."""
    for aid in env.agent_ids:
        if aid in obs:
            obs[aid]["_road_ok"] = env._mode_available(aid, "road")
            obs[aid]["_rail_ok"] = env._mode_available(aid, "rail")
            obs[aid]["_air_ok"]  = env._mode_available(aid, "air")
    return obs


# =======================================================
# Metrics
# =======================================================

class EpisodeMetrics:
    def __init__(self): self.reset()

    def reset(self):
        self.total_cost = self.total_emissions = 0.0
        self.demand_met = self.demand_total = 0.0
        self.disruption_recovery_times: List[int] = []
        self._active: Dict[tuple, int] = {}
        self._step = 0

    def record_step(self, cost, em, met, total):
        self.total_cost += cost; self.total_emissions += em
        self.demand_met += met;  self.demand_total    += total
        self._step += 1

    def record_disruption_start(self, key):
        self._active.setdefault(key, self._step)

    def record_disruption_end(self, key):
        if key in self._active:
            self.disruption_recovery_times.append(self._step - self._active.pop(key))

    @property
    def service_level(self):
        return self.demand_met / self.demand_total if self.demand_total else 1.0

    @property
    def avg_recovery_time(self):
        return float(np.mean(self.disruption_recovery_times)) \
               if self.disruption_recovery_times else 0.0

    def summary(self):
        return dict(
            total_cost        = round(self.total_cost,      2),
            total_emissions   = round(self.total_emissions, 2),
            service_level     = round(self.service_level * 100, 1),
            avg_recovery_time = round(self.avg_recovery_time,   2),
        )


def aggregate_metrics(ms: List[Dict]) -> Dict:
    keys = ["total_cost","total_emissions","service_level","avg_recovery_time"]
    agg  = defaultdict(list)
    for m in ms:
        for k in keys: agg[k].append(m[k])
    return {k: round(float(np.mean(v)), 2) for k, v in agg.items()}


# =======================================================
# Console table
# =======================================================

def print_comparison_table(results):
    hdrs   = ["Policy", "Total Cost", "Emissions", "Service Level %", "Avg Recovery"]
    widths = [10, 13, 13, 17, 14]
    row    = lambda cells: "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))
    sep    = "-" * (sum(widths) + 2 * (len(widths) - 1))
    print(f"\n{sep}\n  POLICY COMPARISON\n{sep}")
    print(row(hdrs)); print(sep)
    for pol, m in results.items():
        print(row([pol, m["total_cost"], m["total_emissions"],
                   f"{m['service_level']}%", m["avg_recovery_time"]]))
    print(sep + "\n")


# =======================================================
# Training curves
# =======================================================

def plot_training_curves(curves, out="outputs/training_curves.png", window=80):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    colours = ["#2563EB", "#16A34A", "#DC2626", "#D97706"]
    fig, ax = plt.subplots(figsize=(11, 5))

    for (label, rews), col in zip(curves.items(), colours):
        eps = np.arange(1, len(rews) + 1)
        ax.plot(eps, rews, alpha=0.1, color=col)
        if len(rews) >= window:
            sm = np.convolve(rews, np.ones(window)/window, mode="valid")
            ax.plot(eps[window-1:], sm, label=f"{label} (MA-{window})",
                    color=col, linewidth=2.3)
        else:
            ax.plot(eps, rews, label=label, color=col, linewidth=2.3)

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Episode Reward", fontsize=12)
    ax.set_title("Training Curves — MARL Carbon-Aware Supply Chain",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  Saved -> {out}")


# =======================================================
# Evaluation bar chart
# =======================================================

def plot_eval_comparison(results, out="outputs/eval_comparison.png"):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pols    = list(results.keys())
    metrics = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    titles  = ["Total Transport Cost (lower=better)",
               "Total CO2 Emissions (lower=better)",
               "Service Level % (higher=better)",
               "Avg Disruption Recovery Steps"]
    colours = ["#2563EB","#16A34A","#F59E0B","#EF4444","#8B5CF6"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(axes.flatten(), metrics, titles):
        vals = [results[p][metric] for p in pols]
        bars = ax.bar(pols, vals, color=colours[:len(pols)],
                      edgecolor="white", linewidth=0.7)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height()*1.015,
                    f"{v:.0f}" if v > 100 else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Policy Evaluation — Trade-off Comparison",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


# =======================================================
# Network snapshot visualisation
# =======================================================

def plot_network_snapshot(env, out="outputs/network_snapshot.png",
                          title="Supply Chain Network"):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.lines  as mlines
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    G    = env.get_graph_snapshot()
    role = nx.get_node_attributes(G, "role")

    # -- Fixed 3-column layout ------------------------------------
    col_x = {"supplier": 0.5, "dc": 3.5, "retailer": 6.5}
    nodes_by_role = defaultdict(list)
    for n, r in role.items(): nodes_by_role[r].append(n)
    for r in nodes_by_role:   nodes_by_role[r].sort()

    pos = {}
    for r, nodes in nodes_by_role.items():
        n = len(nodes)
        for i, nd in enumerate(nodes):
            y = (n - 1) / 2 - i if n > 1 else 0
            pos[nd] = (col_x[r], float(y))

    # -- Node styling ---------------------------------------------
    ROLE_COL = {"supplier": "#22C55E", "dc": "#3B82F6", "retailer": "#F97316"}
    node_col  = [ROLE_COL.get(role.get(n, "dc"), "#94A3B8") for n in G.nodes()]
    invs      = np.array([G.nodes[n]["inventory"] for n in G.nodes()])
    node_size = 600 + 2000 * np.clip(invs / config.MAX_INVENTORY, 0, 1)

    # -- Aggregate edges: one visible edge per (u,v) --------------
    # Show only the "road" mode edge for clarity; colour by disruption
    pair_disrupted: Dict[tuple, bool] = {}
    pair_cap:       Dict[tuple, float] = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        pair = (u, v)
        if pair not in pair_disrupted:
            pair_disrupted[pair] = not d["available"]
            pair_cap[pair]       = d["capacity"]
        else:
            # if ANY mode disrupted, mark red
            if not d["available"]:
                pair_disrupted[pair] = True

    edge_list   = list(pair_disrupted.keys())
    edge_colour = ["#EF4444" if pair_disrupted[e] else "#6B7280" for e in edge_list]
    edge_width  = [1.2 + 2.5 * (pair_cap[e] / 100) for e in edge_list]

    # -- Draw -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("#F0F4F8")
    fig.patch.set_facecolor("#F0F4F8")

    Gs = nx.DiGraph()
    Gs.add_nodes_from(G.nodes())
    Gs.add_edges_from(edge_list)

    nx.draw_networkx_edges(
        Gs, pos, edgelist=edge_list,
        edge_color=edge_colour, width=edge_width,
        arrows=True, arrowsize=20,
        connectionstyle="arc3,rad=0.12", ax=ax,
        min_source_margin=25, min_target_margin=25)

    nx.draw_networkx_nodes(
        Gs, pos, node_color=node_col,
        node_size=node_size, ax=ax, alpha=0.93,
        linewidths=1.5, edgecolors="white")

    # Labels: name + inventory
    labels = {n: f"{n}\n{G.nodes[n]['inventory']:.0f} u" for n in G.nodes()}
    nx.draw_networkx_labels(
        Gs, pos, labels=labels,
        font_size=8, font_weight="bold",
        font_color="#1E293B", ax=ax)

    # -- Column headings -------------------------------------------
    for x, lbl in [(0.5,"Suppliers"), (3.5,"Distribution\nCentres"), (6.5,"Retailers")]:
        ax.annotate(lbl, xy=(x, 1.0), xycoords=("data","axes fraction"),
                    ha="center", va="bottom", fontsize=12, fontweight="bold",
                    color="#1E293B",
                    xytext=(0, 8), textcoords="offset points")

    # -- Legend ---------------------------------------------------
    legend_els = [
        mpatches.Patch(facecolor="#22C55E", edgecolor="white", label="Supplier"),
        mpatches.Patch(facecolor="#3B82F6", edgecolor="white", label="Distribution Centre"),
        mpatches.Patch(facecolor="#F97316", edgecolor="white", label="Retailer"),
        mlines.Line2D([],[],color="#EF4444", linewidth=2.5, label="Disrupted route"),
        mlines.Line2D([],[],color="#6B7280", linewidth=2.0, label="Active route"),
    ]
    ax.legend(handles=legend_els, loc="lower right",
              fontsize=9, framealpha=0.9, edgecolor="#CBD5E1")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=16)
    ax.axis("off")
    fig.tight_layout(pad=2)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


# =======================================================
# Disruption timeline (Gantt)
# =======================================================

def plot_ci_comparison(ms_results: Dict, out="outputs/ci_comparison.png"):
    """
    4-panel bar chart with 95% CI error bars.
    ms_results: {policy -> {metric -> {"mean", "ci95"}}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pols    = list(ms_results.keys())
    metrics = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    titles  = ["Total Transport Cost (lower=better)",
               "Total CO2 Emissions (lower=better)",
               "Service Level % (higher=better)",
               "Avg Disruption Recovery Steps"]
    colours = ["#2563EB", "#16A34A", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, metric, title in zip(axes.flatten(), metrics, titles):
        means  = [ms_results[p][metric]["mean"] for p in pols]
        ci95s  = [ms_results[p][metric]["ci95"] for p in pols]
        bars   = ax.bar(pols, means, color=colours[:len(pols)],
                        edgecolor="white", linewidth=0.7, zorder=3)
        ax.errorbar(pols, means, yerr=ci95s, fmt="none",
                    color="black", capsize=5, linewidth=1.5, zorder=4)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, zorder=0)
        for b, v, ci in zip(bars, means, ci95s):
            label = f"{v:.0f}±{ci:.0f}" if v > 100 else f"{v:.1f}±{ci:.1f}"
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + ci + max(means)*0.01,
                    label, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels(pols, fontsize=9, rotation=15, ha="right")

    fig.suptitle("Policy Comparison — Mean ± 95% CI  (5 seeds)",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_pareto_frontier(ms_results: Dict, out="outputs/pareto_frontier.png"):
    """
    Cost vs Emissions scatter — key Pareto figure for IEEE paper.
    ms_results: {policy -> {metric -> {"mean", "ci95", "all"}}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    colours = {"COST":      "#2563EB",
               "CARBON":    "#16A34A",
               "RANDOM":    "#94A3B8",
               "QL":        "#F59E0B",
               "PPO":       "#8B5CF6",
               "GNN-MAPPO": "#EC4899"}
    markers = {"COST": "s", "CARBON": "D", "RANDOM": "x",
               "QL": "^", "PPO": "o", "GNN-MAPPO": "*"}

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor("#F8FAFC"); fig.patch.set_facecolor("#F8FAFC")

    for pol, data in ms_results.items():
        x_vals = data["total_cost"]["all"]
        y_vals = data["total_emissions"]["all"]
        col    = colours.get(pol, "#64748B")
        mk     = markers.get(pol, "o")
        # Individual seed points (translucent)
        ax.scatter(x_vals, y_vals, color=col, marker=mk, alpha=0.3, s=40, zorder=3)
        # Mean point (opaque, larger)
        ax.scatter(data["total_cost"]["mean"], data["total_emissions"]["mean"],
                   color=col, marker=mk, s=160, zorder=5, label=pol,
                   edgecolors="white", linewidths=1.0)
        # CI ellipse (error bars)
        ax.errorbar(data["total_cost"]["mean"], data["total_emissions"]["mean"],
                    xerr=data["total_cost"]["ci95"],
                    yerr=data["total_emissions"]["ci95"],
                    fmt="none", color=col, alpha=0.6, capsize=4, linewidth=1.5)
        # Label
        ax.annotate(pol,
                    xy=(data["total_cost"]["mean"], data["total_emissions"]["mean"]),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5, fontweight="bold", color=col)

    ax.set_xlabel("Total Operational Cost (lower is better)", fontsize=12)
    ax.set_ylabel("Total CO2 Emissions (lower is better)", fontsize=12)
    ax.set_title("Carbon–Cost Pareto Frontier Across Policies\n"
                 "(Mean ± 95% CI, 5 seeds)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Annotate ideal region
    ax.annotate("<- Ideal region\n   (low cost,\n    low emissions)",
                xy=(ax.get_xlim()[0], ax.get_ylim()[0]),
                xytext=(0.04, 0.05), textcoords="axes fraction",
                fontsize=8, color="#475569",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_attention_heatmap(gnn_agent, obs: Dict, node_names: List[str] = None,
                           out: str = "outputs/attention_heatmap.png"):
    """
    Visualise GAT layer-2 attention weights as a heatmap.
    Requires gnn_agent to be a GNNPPOAgent with encoder_type='gat'.
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
    except ImportError:
        print("  [skip] torch/matplotlib not installed"); return

    if not hasattr(gnn_agent, "net"):
        print("  [skip] agent has no .net attribute"); return
    if getattr(gnn_agent.net, "encoder_type", "gat") != "gat":
        print("  [skip] attention heatmap only for GAT encoder"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    nf = torch.tensor(obs["_node_feats"], dtype=torch.float32)
    ea = torch.tensor(obs["_edge_adj"],   dtype=torch.float32)
    names = obs.get("_node_names", [f"N{i}" for i in range(nf.shape[0])])

    with torch.no_grad():
        _, alpha = gnn_agent.net.gnn(nf, ea, return_attn=True)
    alpha_np = alpha.cpu().numpy()

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.6 + 1),
                                    max(5, len(names) * 0.5 + 1)))
    try:
        import matplotlib.colors as mcolors
        im = ax.imshow(alpha_np, cmap="Blues", aspect="auto",
                       norm=mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=alpha_np.max()))
    except Exception:
        im = ax.imshow(alpha_np, cmap="Blues", aspect="auto")

    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Source node j (attends to)", fontsize=10)
    ax.set_ylabel("Target node i (aggregating)", fontsize=10)
    ax.set_title("GAT Layer-2 Attention Weights\n(row i = attention distribution for node i)",
                 fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attention weight α")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_scalability_analysis(scale_results: Dict,
                               out: str = "outputs/scalability.png"):
    """
    Line plots: training time and performance vs network size.
    scale_results: {label -> {"n_nodes", "train_time_s",
                               "service_level", "total_cost", "total_emissions"}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    labels   = list(scale_results.keys())
    n_nodes  = [scale_results[l]["n_nodes"]       for l in labels]
    times    = [scale_results[l]["train_time_s"]  for l in labels]
    svc      = [scale_results[l]["service_level"] for l in labels]
    cost     = [scale_results[l]["total_cost"]    for l in labels]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, vals, title, ylabel, col in zip(
        axes,
        [times,          svc,               cost],
        ["Training Time","Service Level %", "Total Cost"],
        ["Seconds",      "%",               "Cost units"],
        ["#2563EB",      "#16A34A",         "#F59E0B"]
    ):
        ax.plot(n_nodes, vals, marker="o", color=col, linewidth=2.3, markersize=8)
        for x, y in zip(n_nodes, vals):
            ax.annotate(f"{y:.1f}", xy=(x, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_xlabel("Network Size (nodes)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(n_nodes)
        ax.set_xticklabels([str(n) for n in n_nodes])
        ax.grid(True, alpha=0.3)

    fig.suptitle("GNN-MAPPO Scalability Analysis",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_disruption_severity_curves(severity_results: Dict,
                                     out: str = "outputs/disruption_severity.png"):
    """
    4-panel: each metric vs disruption rate lambda.
    severity_results: {lambda_val -> {policy_label -> {metric -> {mean, ci95}}}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    lambdas  = sorted(severity_results.keys())
    policies = list(next(iter(severity_results.values())).keys())
    metrics  = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    titles   = ["Total Cost", "CO2 Emissions",
                "Service Level %", "Avg Recovery Steps"]
    colours  = ["#2563EB","#16A34A","#F59E0B","#EF4444","#8B5CF6","#EC4899"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(axes.flatten(), metrics, titles):
        for pol, col in zip(policies, colours):
            means = [severity_results[l][pol][metric]["mean"] for l in lambdas]
            ci95s = [severity_results[l][pol][metric]["ci95"] for l in lambdas]
            ax.plot(lambdas, means, marker="o", label=pol,
                    color=col, linewidth=2)
            ax.fill_between(lambdas,
                            [m - c for m, c in zip(means, ci95s)],
                            [m + c for m, c in zip(means, ci95s)],
                            alpha=0.15, color=col)
        ax.set_xlabel("Disruption Rate lambda", fontsize=10)
        ax.set_ylabel(title, fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Performance vs Disruption Severity (lambda)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_reward_ablation(ablation_results: Dict,
                          out: str = "outputs/reward_ablation.png"):
    """
    Pareto-style: cost vs emissions for varying carbon weight w3.
    ablation_results: {w3 -> {metric -> {"mean", "ci95", "all"}}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    w3_vals = sorted(ablation_results.keys())
    costs   = [ablation_results[w]["total_cost"]["mean"]      for w in w3_vals]
    emits   = [ablation_results[w]["total_emissions"]["mean"] for w in w3_vals]
    svc     = [ablation_results[w]["service_level"]["mean"]   for w in w3_vals]

    cmap    = cm.get_cmap("plasma", len(w3_vals))
    colours = [cmap(i) for i in range(len(w3_vals))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    sc = ax.scatter(costs, emits, c=w3_vals, cmap="plasma",
                    s=200, zorder=5, edgecolors="white", linewidths=1.2)
    plt.colorbar(sc, ax=ax, label="Carbon weight w3")
    for w, x, y in zip(w3_vals, costs, emits):
        ax.annotate(f"w3={w}", xy=(x, y), xytext=(5, 5),
                    textcoords="offset points", fontsize=8.5, fontweight="bold")
    if len(w3_vals) > 1:
        ax.plot(costs, emits, "--", color="#94A3B8", linewidth=1.2, zorder=2)
    ax.set_xlabel("Total Operational Cost", fontsize=11)
    ax.set_ylabel("Total CO2 Emissions", fontsize=11)
    ax.set_title("Carbon-Cost Pareto Frontier\n(varying reward weight w3)",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.annotate("<- Ideal region", xy=(min(costs), min(emits)),
                xytext=(0.05, 0.05), textcoords="axes fraction",
                fontsize=8, color="#475569")

    ax2 = axes[1]
    ax2.plot(w3_vals, svc, marker="o", color="#16A34A", linewidth=2.3, markersize=8)
    for x, y in zip(w3_vals, svc):
        ax2.annotate(f"{y:.1f}%", xy=(x, y), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8.5)
    ax2.set_xlabel("Carbon weight w3", fontsize=11)
    ax2.set_ylabel("Service Level %", fontsize=11)
    ax2.set_title("Service Level vs Carbon Weight", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Reward Weight Ablation Study  (w3 = Carbon Penalty Weight)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_gnn_arch_comparison(arch_results: Dict,
                              out: str = "outputs/gnn_arch_ablation.png"):
    """
    4-panel bar chart comparing GCN vs GAT vs GraphSAGE.
    arch_results: {arch_name -> {metric -> {mean, ci95}}}
    """
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    archs   = list(arch_results.keys())
    metrics = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    titles  = ["Total Cost (lower=better)", "CO2 Emissions (lower=better)",
               "Service Level % (higher=better)", "Avg Recovery Steps"]
    colours = ["#2563EB", "#16A34A", "#F59E0B", "#EF4444"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric, title, col in zip(axes.flatten(), metrics, titles, colours):
        means = [arch_results[a][metric]["mean"] for a in archs]
        ci95s = [arch_results[a][metric]["ci95"] for a in archs]
        bars  = ax.bar(archs, means, color=col, edgecolor="white", alpha=0.85, zorder=3)
        ax.errorbar(archs, means, yerr=ci95s, fmt="none",
                    color="black", capsize=5, linewidth=1.5, zorder=4)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, zorder=0)
        for b, v, ci in zip(bars, means, ci95s):
            lbl = f"{v:.0f}±{ci:.0f}" if v > 100 else f"{v:.1f}±{ci:.1f}"
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + ci + max(means)*0.01,
                    lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("GNN Architecture Ablation: GCN vs GAT vs GraphSAGE\n(Mean ± 95% CI)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")


def plot_disruption_timeline(disruption_log: List[Dict],
                              episode_length: int = config.EPISODE_LENGTH,
                              out: str = "outputs/disruption_timeline.png"):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("  [skip] matplotlib not installed"); return

    if not disruption_log:
        print("  [info] No disruptions recorded — skipping timeline"); return

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # Build intervals per edge label
    intervals: Dict[str, List] = defaultdict(list)
    active: Dict[str, int]     = {}

    for ev in disruption_log:
        label = f"{ev['edge']} [{ev['mode']}]"
        step  = ev["step"]
        if ev["event"] == "DISRUPTED":
            active[label] = step
        elif ev["event"] == "RECOVERED" and label in active:
            intervals[label].append((active.pop(label), step))

    # Close still-open disruptions at episode end
    for label, start in active.items():
        intervals[label].append((start, episode_length))

    if not intervals:
        print("  [info] No complete disruption intervals"); return

    edges  = sorted(intervals.keys())
    n_rows = len(edges)
    fig_h  = max(3, n_rows * 0.55 + 1.5)

    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.set_facecolor("#F8FAFC"); fig.patch.set_facecolor("#F8FAFC")

    for y, edge in enumerate(edges):
        # Background: available
        ax.barh(y, episode_length, left=0, height=0.5,
                color="#DBEAFE", alpha=0.6, zorder=0)
        # Disruption windows
        for start, end in intervals[edge]:
            ax.barh(y, end - start, left=start, height=0.5,
                    color="#EF4444", alpha=0.85, edgecolor="white",
                    linewidth=0.6, zorder=2)
            # duration label
            dur = end - start
            if dur >= 2:
                ax.text(start + dur/2, y, f"{dur}",
                        ha="center", va="center",
                        fontsize=7.5, color="white", fontweight="bold")

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(edges, fontsize=8.5)
    ax.set_xlabel("Simulation Timestep", fontsize=11)
    ax.set_xlim(0, episode_length)
    ax.set_title("Disruption Timeline — Single Evaluation Episode",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.35, linestyle="--")
    ax.legend(handles=[
        mpatches.Patch(color="#EF4444", alpha=0.85, label="Disrupted"),
        mpatches.Patch(color="#DBEAFE", alpha=0.8,  label="Available"),
    ], loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved -> {out}")
