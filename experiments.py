"""
experiments.py — Structured ablation experiments for IEEE paper.

Experiments (Phase 5):
  Exp 2: Disruption severity scaling  (lambda = 0.1 … 0.7)
  Exp 3: Network scalability          (10 / 50 / 100 nodes)
  Exp 4: Reward weight ablation       (w3 ∈ {0, 0.5, 1.0, 1.5, 2.0})
  Exp 5: GNN architecture ablation    (GCN vs GAT vs GraphSAGE)

All results saved as JSON to outputs/experiments/.
"""

import os, json, time
from typing import Dict, List

import numpy as np

import config
from environment import SupplyChainEnv
from gnn_agent   import build_gnn_agents
from agents      import build_baseline_agents, build_dqn_agents, TORCH_AVAILABLE
from training    import train_ppo_agents, train_dqn_agents
from evaluation  import evaluate_policy_multiseed, evaluate_all_multiseed


EXP_DIR = "outputs/experiments"


def _save_json(data, filename: str):
    os.makedirs(EXP_DIR, exist_ok=True)
    path = os.path.join(EXP_DIR, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved -> {path}")


def _quick_train_gnn(env, n_episodes: int, encoder_type: str = "gat"):
    """Train GNN agents for n_episodes and return them."""
    agents = build_gnn_agents(env, encoder_type=encoder_type)
    log    = []
    for ep in range(1, n_episodes + 1):
        obs = env.reset(); ep_r = 0.0; done = False
        while not done:
            acts = {aid: agents[aid].select_action(obs[aid]) for aid in env.agent_ids}
            nobs, rewards, done, info = env.step(acts)
            for aid in env.agent_ids:
                agents[aid].store_transition(rewards[aid] / config.REWARD_SCALE, done)
                if agents[aid].buffer_full():
                    agents[aid].update_from_buffer()
            obs = nobs; ep_r += info["r_global"]
        for aid in env.agent_ids:
            agents[aid].update_from_buffer()
        log.append(ep_r)
    return agents, log


def _eval_multiseed(build_fn, seeds, n_per_seed=15):
    """Evaluate a policy across seeds. build_fn(env) -> agents dict."""
    keys = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    from scipy import stats as scipy_stats
    per_seed = {k: [] for k in keys}
    for seed in seeds:
        env    = SupplyChainEnv(seed=seed)
        agents = build_fn(env)
        m      = evaluate_policy_multiseed(lambda e: agents, [seed],
                                            n_per_seed=n_per_seed, greedy=False)
        for k in keys:
            per_seed[k].append(m[k]["mean"])
    result = {}
    for k in keys:
        vals = np.array(per_seed[k])
        n    = len(vals)
        se   = scipy_stats.sem(vals) if n > 1 else 0.0
        ci95 = float(scipy_stats.t.ppf(0.975, df=max(1, n - 1)) * se)
        result[k] = {"mean": float(np.mean(vals)), "ci95": round(ci95, 2),
                     "all":  vals.tolist()}
    return result


# ===============================================================
# Experiment 2: Disruption Severity Scaling
# ===============================================================

def run_disruption_severity_experiment(
    lambda_values: List[float] = None,
    seeds: List[int] = None,
    n_train: int = 500,
    n_eval:  int = 15,
) -> Dict:
    """
    For each disruption rate lambda, train GNN-MAPPO and compare against
    COST and CARBON baselines. Returns nested dict:
    {lambda -> {policy_label -> {metric -> {mean, ci95, all}}}}
    """
    if lambda_values is None:
        lambda_values = [0.1, 0.3, 0.5, 0.7]
    if seeds is None:
        seeds = [config.RANDOM_SEED + i for i in range(3)]

    if not TORCH_AVAILABLE:
        print("  [skip] Exp 2 requires PyTorch"); return {}

    print(f"\n{'='*60}")
    print(f"  Experiment 2: Disruption Severity Scaling")
    print(f"  lambda values: {lambda_values}  |  seeds: {seeds}  |  {n_train} train ep")
    print(f"{'='*60}")

    results = {}

    for lam in lambda_values:
        print(f"\n  lambda = {lam:.2f} -------------------------------------")
        lam_results = {}

        # GNN-MAPPO: train one set of agents per seed, evaluate on that seed
        def _gnn_build_fn(env):
            agents, _ = _quick_train_gnn(env, n_train)
            return agents

        from scipy import stats as scipy_stats
        gnn_per_seed = {"total_cost": [], "total_emissions": [],
                        "service_level": [], "avg_recovery_time": []}
        for seed in seeds:
            env    = SupplyChainEnv(seed=seed, disruption_rate=lam)
            agents, _ = _quick_train_gnn(env, n_train)

            def _fn(e): return agents
            r = evaluate_policy_multiseed(_fn, [seed], n_per_seed=n_eval, greedy=False)
            for k in gnn_per_seed:
                gnn_per_seed[k].append(r[k]["mean"])

        for k, vals in gnn_per_seed.items():
            arr  = np.array(vals)
            se   = scipy_stats.sem(arr) if len(arr) > 1 else 0.0
            ci95 = float(scipy_stats.t.ppf(0.975, df=max(1, len(arr)-1)) * se)
            gnn_per_seed[k] = {"mean": float(arr.mean()), "ci95": round(ci95, 2),
                                "all": arr.tolist()}
        lam_results["GNN-MAPPO"] = gnn_per_seed

        # Baselines (no training needed)
        for pol_name, pol_key in [("COST", "cost"), ("CARBON", "carbon")]:
            per_seed = {"total_cost": [], "total_emissions": [],
                        "service_level": [], "avg_recovery_time": []}
            for seed in seeds:
                env = SupplyChainEnv(seed=seed, disruption_rate=lam)
                def _bfn(e, pk=pol_key): return build_baseline_agents(e, pk)
                r = evaluate_policy_multiseed(_bfn, [seed], n_per_seed=n_eval, greedy=False)
                for k in per_seed:
                    per_seed[k].append(r[k]["mean"])
            for k, vals in per_seed.items():
                arr  = np.array(vals)
                se   = scipy_stats.sem(arr) if len(arr) > 1 else 0.0
                ci95 = float(scipy_stats.t.ppf(0.975, df=max(1, len(arr)-1)) * se)
                per_seed[k] = {"mean": float(arr.mean()), "ci95": round(ci95, 2),
                                "all": arr.tolist()}
            lam_results[pol_name] = per_seed

        results[lam] = lam_results
        print(f"    GNN Svc={lam_results['GNN-MAPPO']['service_level']['mean']:.1f}%  "
              f"Cost={lam_results['GNN-MAPPO']['total_cost']['mean']:.0f}")

    _save_json({str(k): v for k, v in results.items()},
               "disruption_severity.json")
    return results


# ===============================================================
# Experiment 3: Network Scale
# ===============================================================

def run_network_scale_experiment(
    network_configs: List[tuple] = None,
    seeds: List[int] = None,
    n_train: int = 500,
    n_eval:  int = 10,
) -> Dict:
    """
    For each (n_sup, n_dc, n_ret) config, train GNN-MAPPO and measure
    performance + training time.
    Returns: {label -> {n_nodes, train_time_s, service_level, ...}}
    """
    if network_configs is None:
        # (n_sup, n_dc, n_ret)
        network_configs = [(2, 3, 5), (5, 10, 15), (10, 20, 30)]
    if seeds is None:
        seeds = [config.RANDOM_SEED]

    if not TORCH_AVAILABLE:
        print("  [skip] Exp 3 requires PyTorch"); return {}

    print(f"\n{'='*60}")
    print(f"  Experiment 3: Network Scalability")
    print(f"  Configs: {network_configs}")
    print(f"{'='*60}")

    results = {}

    for (ns, nd, nr) in network_configs:
        n_nodes = ns + nd + nr
        label   = f"{n_nodes} nodes"
        print(f"\n  {label}  ({ns}S + {nd}DC + {nr}R) ------------------")

        # Temporarily patch config
        _orig_s = config.NUMBER_OF_SUPPLIERS
        _orig_d = config.NUMBER_OF_DISTRIBUTION_CENTERS
        _orig_r = config.NUMBER_OF_RETAILERS
        config.NUMBER_OF_SUPPLIERS            = ns
        config.NUMBER_OF_DISTRIBUTION_CENTERS = nd
        config.NUMBER_OF_RETAILERS            = nr

        env = SupplyChainEnv(seed=seeds[0])

        t0 = time.time()
        agents, _ = _quick_train_gnn(env, n_train)
        train_time = time.time() - t0

        # Measure inference latency
        obs = env.reset()
        t_inf = time.time()
        for _ in range(50):
            {aid: agents[aid].select_action(obs[aid]) for aid in env.agent_ids}
        inf_latency_ms = (time.time() - t_inf) / 50 * 1000

        # Evaluate
        from scipy import stats as scipy_stats
        all_svc = []; all_cost = []; all_em = []
        for seed in seeds:
            env2   = SupplyChainEnv(seed=seed)
            agents2, _ = _quick_train_gnn(env2, n_train // 2)
            def _fn(e): return agents2
            r = evaluate_policy_multiseed(_fn, [seed], n_per_seed=n_eval, greedy=False)
            all_svc.append(r["service_level"]["mean"])
            all_cost.append(r["total_cost"]["mean"])
            all_em.append(r["total_emissions"]["mean"])

        results[label] = {
            "n_nodes":        n_nodes,
            "n_sup":          ns, "n_dc": nd, "n_ret": nr,
            "train_time_s":   round(train_time, 2),
            "inf_latency_ms": round(inf_latency_ms, 3),
            "service_level":  round(float(np.mean(all_svc)),  2),
            "total_cost":     round(float(np.mean(all_cost)), 2),
            "total_emissions":round(float(np.mean(all_em)),   2),
        }
        print(f"    Train {train_time:.1f}s  Inf {inf_latency_ms:.2f}ms  "
              f"Svc={results[label]['service_level']:.1f}%")

        # Restore config
        config.NUMBER_OF_SUPPLIERS            = _orig_s
        config.NUMBER_OF_DISTRIBUTION_CENTERS = _orig_d
        config.NUMBER_OF_RETAILERS            = _orig_r

    _save_json(results, "scalability.json")
    return results


# ===============================================================
# Experiment 4: Reward Weight Ablation
# ===============================================================

def run_reward_ablation_experiment(
    carbon_weights: List[float] = None,
    seeds: List[int] = None,
    n_train: int = 500,
    n_eval:  int = 15,
) -> Dict:
    """
    For each carbon weight w3, train GNN-MAPPO with that weight and evaluate.
    Returns: {w3 -> {metric -> {mean, ci95, all}}}
    """
    if carbon_weights is None:
        carbon_weights = [0.0, 0.5, 1.0, 1.5, 2.0]
    if seeds is None:
        seeds = [config.RANDOM_SEED + i for i in range(3)]

    if not TORCH_AVAILABLE:
        print("  [skip] Exp 4 requires PyTorch"); return {}

    print(f"\n{'='*60}")
    print(f"  Experiment 4: Reward Weight Ablation (carbon weight w3)")
    print(f"  w3 values: {carbon_weights}  |  seeds: {seeds}")
    print(f"{'='*60}")

    results = {}
    from scipy import stats as scipy_stats

    for w3 in carbon_weights:
        print(f"\n  w3 = {w3:.2f} -------------------------------------")
        per_seed = {"total_cost": [], "total_emissions": [],
                    "service_level": [], "avg_recovery_time": []}

        for seed in seeds:
            env = SupplyChainEnv(seed=seed, carbon_weight=w3)
            agents, _ = _quick_train_gnn(env, n_train)

            def _fn(e): return agents
            r = evaluate_policy_multiseed(_fn, [seed], n_per_seed=n_eval, greedy=False)
            for k in per_seed:
                per_seed[k].append(r[k]["mean"])

        agg = {}
        for k, vals in per_seed.items():
            arr  = np.array(vals)
            se   = scipy_stats.sem(arr) if len(arr) > 1 else 0.0
            ci95 = float(scipy_stats.t.ppf(0.975, df=max(1, len(arr)-1)) * se)
            agg[k] = {"mean": float(arr.mean()), "ci95": round(ci95, 2),
                      "all": arr.tolist()}
        results[w3] = agg
        print(f"    Cost={agg['total_cost']['mean']:.0f}  "
              f"Emissions={agg['total_emissions']['mean']:.0f}  "
              f"Svc={agg['service_level']['mean']:.1f}%")

    _save_json({str(k): v for k, v in results.items()},
               "reward_ablation.json")
    return results


# ===============================================================
# Experiment 5: GNN Architecture Ablation
# ===============================================================

def run_gnn_arch_ablation(
    arch_types: List[str] = None,
    seeds: List[int] = None,
    n_train: int = 500,
    n_eval:  int = 15,
) -> Dict:
    """
    Compare GCN vs GAT vs GraphSAGE as the graph encoder.
    Returns: {arch_name -> {metric -> {mean, ci95, all}}}
    """
    if arch_types is None:
        arch_types = ["gcn", "gat", "sage"]
    if seeds is None:
        seeds = [config.RANDOM_SEED + i for i in range(3)]

    if not TORCH_AVAILABLE:
        print("  [skip] Exp 5 requires PyTorch"); return {}

    print(f"\n{'='*60}")
    print(f"  Experiment 5: GNN Architecture Ablation")
    print(f"  Architectures: {arch_types}  |  seeds: {seeds}")
    print(f"{'='*60}")

    results = {}
    from scipy import stats as scipy_stats

    for arch in arch_types:
        arch_label = {"gcn": "GCN", "gat": "GAT (ours)", "sage": "GraphSAGE"}.get(arch, arch.upper())
        print(f"\n  {arch_label} -----------------------------------------")
        per_seed = {"total_cost": [], "total_emissions": [],
                    "service_level": [], "avg_recovery_time": []}

        for seed in seeds:
            env = SupplyChainEnv(seed=seed)
            agents, _ = _quick_train_gnn(env, n_train, encoder_type=arch)

            def _fn(e): return agents
            r = evaluate_policy_multiseed(_fn, [seed], n_per_seed=n_eval, greedy=False)
            for k in per_seed:
                per_seed[k].append(r[k]["mean"])

        agg = {}
        for k, vals in per_seed.items():
            arr  = np.array(vals)
            se   = scipy_stats.sem(arr) if len(arr) > 1 else 0.0
            ci95 = float(scipy_stats.t.ppf(0.975, df=max(1, len(arr)-1)) * se)
            agg[k] = {"mean": float(arr.mean()), "ci95": round(ci95, 2),
                      "all": arr.tolist()}
        results[arch_label] = agg
        print(f"    Cost={agg['total_cost']['mean']:.0f}  "
              f"Svc={agg['service_level']['mean']:.1f}%")

    _save_json(results, "gnn_arch_ablation.json")
    return results


# ===============================================================
# Run all experiments
# ===============================================================

def run_all_experiments(fast: bool = False) -> Dict:
    """
    Run all 4 ablation experiments.
    fast=True uses minimal episodes/seeds for quick testing.
    Returns: dict with all experiment results.
    """
    n_train = 200 if fast else 500
    seeds   = [config.RANDOM_SEED] if fast else [config.RANDOM_SEED + i for i in range(3)]
    lambdas = [0.1, 0.5] if fast else [0.1, 0.3, 0.5, 0.7]
    weights = [0.0, 1.0, 2.0] if fast else [0.0, 0.5, 1.0, 1.5, 2.0]
    archs   = ["gcn", "gat", "sage"]

    print("\n" + "="*65)
    print("  Running Ablation Experiments (Phase 5)")
    print("="*65)

    all_results = {}

    all_results["severity"]    = run_disruption_severity_experiment(
        lambda_values=lambdas, seeds=seeds, n_train=n_train)
    all_results["scalability"] = run_network_scale_experiment(
        seeds=seeds, n_train=n_train)
    all_results["reward_abl"]  = run_reward_ablation_experiment(
        carbon_weights=weights, seeds=seeds, n_train=n_train)
    all_results["arch_abl"]    = run_gnn_arch_ablation(
        arch_types=archs, seeds=seeds, n_train=n_train)

    return all_results


if __name__ == "__main__":
    import sys
    fast = "--fast" in sys.argv
    run_all_experiments(fast=fast)
