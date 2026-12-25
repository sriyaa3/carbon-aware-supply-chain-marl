"""
evaluation.py — Policy evaluation: single-seed and multi-seed with 95% CI.
"""

import numpy as np
from scipy import stats

import config
from environment import SupplyChainEnv
from agents import TabularQLearningAgent, build_baseline_agents
from utils import aggregate_metrics

# -- Metric display labels ------------------------------------------------------
METRIC_LABELS = {
    "total_cost":       "Total Cost",
    "total_emissions":  "CO2 Emissions",
    "service_level":    "Service Level %",
    "avg_recovery_time":"Avg Recovery",
}


# -------------------------------------------------------------
# Single episode runner
# -------------------------------------------------------------

def _run_episode(env, agents, greedy=True):
    obs = env.reset()
    done = False
    while not done:
        acts = {}
        for aid in env.agent_ids:
            a = agents[aid]
            acts[aid] = (a.select_action_greedy(obs[aid])
                         if greedy and isinstance(a, TabularQLearningAgent)
                         else a.select_action(obs[aid]))
        obs, _, done, _ = env.step(acts)
    summary = env.metrics.summary()
    summary["carbon_deposit_kg"]  = round(env.carbon_ledger.total_kg, 3)
    summary["carbon_deposit_inr"] = round(env.carbon_ledger.total_inr, 2)
    return summary


# -------------------------------------------------------------
# Single-seed evaluation
# -------------------------------------------------------------

def evaluate_policy(env, agents, n=config.NUM_EVAL_EPISODES, greedy=True):
    results = [_run_episode(env, agents, greedy) for _ in range(n)]
    agg = aggregate_metrics(results)
    # Also aggregate carbon deposit
    import numpy as np
    agg["carbon_deposit_kg"]  = round(float(np.mean([r.get("carbon_deposit_kg", 0) for r in results])), 3)
    agg["carbon_deposit_inr"] = round(float(np.mean([r.get("carbon_deposit_inr", 0) for r in results])), 2)
    return agg


# -------------------------------------------------------------
# Multi-seed evaluation  ->  mean ± 95% CI per metric
# -------------------------------------------------------------

def evaluate_policy_multiseed(build_agents_fn, seeds,
                               n_per_seed=config.NUM_EVAL_EPISODES,
                               greedy=True):
    """
    Run evaluation across multiple random seeds.

    build_agents_fn : callable(env) -> dict of agents
    seeds           : list[int]
    Returns         : dict  metric -> {"mean", "ci95", "all"}
    """
    keys = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    per_seed = {k: [] for k in keys}

    for seed in seeds:
        env    = SupplyChainEnv(seed=seed)
        agents = build_agents_fn(env)
        m      = evaluate_policy(env, agents, n=n_per_seed, greedy=greedy)
        for k in keys:
            per_seed[k].append(m[k])

    result = {}
    for k in keys:
        vals = np.array(per_seed[k])
        n    = len(vals)
        se   = stats.sem(vals) if n > 1 else 0.0
        ci95 = float(stats.t.ppf(0.975, df=max(1, n - 1)) * se)
        result[k] = {"mean": float(np.mean(vals)),
                     "ci95": round(ci95, 2),
                     "all":  vals.tolist()}
    return result


# -------------------------------------------------------------
# Evaluate all policies (single-seed, for quick comparison table)
# -------------------------------------------------------------

def evaluate_all_policies(trained_ql_agents, trained_ppo_agents=None,
                           trained_gnn_agents=None, trained_dqn_agents=None,
                           trained_no_carbon_agents=None,
                           num_eval_episodes=config.NUM_EVAL_EPISODES,
                           seed=config.RANDOM_SEED):
    results = {}
    policies = ["cost", "carbon", "random", "ql"]
    if trained_dqn_agents:       policies.append("dqn")
    if trained_ppo_agents:       policies.append("ppo")
    if trained_no_carbon_agents: policies.append("no_carbon")
    if trained_gnn_agents:       policies.append("gnn")

    for policy in policies:
        env = SupplyChainEnv(seed=seed)
        if   policy == "ql":        agents = trained_ql_agents
        elif policy == "ppo":       agents = trained_ppo_agents
        elif policy == "gnn":       agents = trained_gnn_agents
        elif policy == "dqn":       agents = trained_dqn_agents
        elif policy == "no_carbon": agents = trained_no_carbon_agents
        else:                       agents = build_baseline_agents(env, policy)

        label = {"no_carbon": "NO-CARBON", "gnn": "GNN-MAPPO"}.get(policy, policy.upper())
        print(f"  Evaluating {label:<12}", end=" ... ", flush=True)
        m = evaluate_policy(env, agents, num_eval_episodes,
                            greedy=(policy in ("ql",)))
        results[label] = m
        print(f"Cost={m['total_cost']:>8.0f}  "
              f"Emissions={m['total_emissions']:>9.0f}  "
              f"Svc={m['service_level']:>5.1f}%  "
              f"Recovery={m['avg_recovery_time']:.1f}")
    return results


# -------------------------------------------------------------
# Wilcoxon signed-rank significance test (IEEE requirement)
# -------------------------------------------------------------

def wilcoxon_significance_test(results_a: dict, results_b: dict,
                                metric: str = "service_level") -> dict:
    """
    Non-parametric Wilcoxon signed-rank test between two policies.
    results_a / results_b: {metric -> {"mean", "ci95", "all"}}
    Returns {"statistic", "p_value", "significant"} (significant iff p < 0.05).
    """
    a = np.array(results_a[metric]["all"])
    b = np.array(results_b[metric]["all"])
    if len(a) < 2 or np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}
    try:
        stat, pval = stats.wilcoxon(a, b, alternative="two-sided")
    except Exception:
        # Wilcoxon requires at least 1 non-zero difference
        stat, pval = 0.0, 1.0
    return {"statistic": float(stat), "p_value": float(pval),
            "significant": float(pval) < 0.05}


def print_significance_table(ms_results: dict,
                              reference_policy: str = "GNN-MAPPO") -> None:
    """
    Print pairwise Wilcoxon p-values comparing each policy to reference_policy.
    """
    if reference_policy not in ms_results:
        print(f"  [Wilcoxon] Reference policy '{reference_policy}' not found.")
        return
    metrics = ["total_cost", "total_emissions", "service_level", "avg_recovery_time"]
    ref     = ms_results[reference_policy]
    print(f"\n  Wilcoxon Significance vs {reference_policy}  (p < 0.05 = *)")
    hdr = f"  {'Policy':<14}" + "".join(f"  {METRIC_LABELS[m]:<18}" for m in metrics)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for pol, data in ms_results.items():
        if pol == reference_policy:
            continue
        row = f"  {pol:<14}"
        for m in metrics:
            r = wilcoxon_significance_test(ref, data, m)
            sig = "*" if r["significant"] else " "
            row += f"  p={r['p_value']:.3f}{sig:<16}"
        print(row)


# -------------------------------------------------------------
# Multi-seed comparison  ->  used for paper's main results table
# -------------------------------------------------------------

def evaluate_all_multiseed(trained_ql_agents, trained_ppo_agents=None,
                            trained_gnn_agents=None, trained_dqn_agents=None,
                            trained_no_carbon_agents=None,
                            seeds=None,
                            n_per_seed=config.NUM_EVAL_EPISODES):
    """
    Returns dict: policy_label -> {metric -> {mean, ci95, all}}
    Used to generate CI bar charts and the Pareto frontier.
    """
    if seeds is None:
        seeds = [config.RANDOM_SEED + i for i in range(5)]

    def _baseline_fn(policy):
        def fn(env):
            return build_baseline_agents(env, policy)
        return fn

    def _ql_fn(env):        return trained_ql_agents
    def _ppo_fn(env):       return trained_ppo_agents
    def _gnn_fn(env):       return trained_gnn_agents
    def _dqn_fn(env):       return trained_dqn_agents
    def _nocarbon_fn(env):  return trained_no_carbon_agents

    tasks = [("COST",   _baseline_fn("cost"),   False),
             ("CARBON", _baseline_fn("carbon"),  False),
             ("RANDOM", _baseline_fn("random"),  False),
             ("QL",     _ql_fn,                  True)]
    if trained_dqn_agents:
        tasks.append(("DQN", _dqn_fn, False))
    if trained_ppo_agents:
        tasks.append(("PPO", _ppo_fn, False))
    if trained_no_carbon_agents:
        tasks.append(("NO-CARBON", _nocarbon_fn, False))
    if trained_gnn_agents:
        tasks.append(("GNN-MAPPO", _gnn_fn, False))

    results = {}
    for label, fn, greedy in tasks:
        print(f"  Multi-seed eval {label:<12} ({len(seeds)} seeds)", end=" ... ", flush=True)
        r = evaluate_policy_multiseed(fn, seeds, n_per_seed=n_per_seed, greedy=greedy)
        results[label] = r
        print(f"Cost={r['total_cost']['mean']:.0f}±{r['total_cost']['ci95']:.0f}  "
              f"Svc={r['service_level']['mean']:.1f}±{r['service_level']['ci95']:.1f}%")
    return results
