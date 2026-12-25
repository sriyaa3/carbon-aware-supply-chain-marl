"""
main.py — Entry point.

  python main.py                  full train + eval + all paper figures
  python main.py --demo           live step-by-step disruption demo
  python main.py --force-retrain  ignore saved checkpoints
  python main.py --skip-ppo       skip flat PPO even if torch present
  python main.py --skip-gnn       skip GNN-MAPPO training
  python main.py --skip-dqn       skip DQN baseline training
  python main.py --no-carbon      include MARL w/o Carbon baseline
  python main.py --run-experiments  run ablation experiments (slow)
  python main.py --fast-experiments  run experiments with minimal episodes
"""

import os, sys, time
import config
from utils import (set_seed, print_comparison_table,
                   plot_training_curves, plot_eval_comparison,
                   plot_network_snapshot, plot_disruption_timeline,
                   plot_ci_comparison, plot_pareto_frontier,
                   plot_attention_heatmap, plot_scalability_analysis,
                   plot_disruption_severity_curves, plot_reward_ablation,
                   plot_gnn_arch_comparison)
from environment import SupplyChainEnv
from agents import (build_rl_agents, build_ppo_agents, build_dqn_agents,
                    save_all_agents, load_all_agents,
                    TORCH_AVAILABLE)
from gnn_agent  import build_gnn_agents
from training   import train_ql_agents, train_ppo_agents, train_dqn_agents
from evaluation import (evaluate_all_policies, evaluate_all_multiseed,
                        print_significance_table)


# =======================================================
# GNN training loop  (same interface as train_ppo_agents)
# =======================================================

def train_gnn_agents(env, agents, num_episodes=config.NUM_TRAIN_EPISODES,
                     verbose=True):
    import numpy as np
    log = []
    for ep in range(1, num_episodes + 1):
        obs = env.reset(); ep_r = 0.0; done = False
        while not done:
            acts = {aid: agents[aid].select_action(obs[aid])
                    for aid in env.agent_ids}
            nobs, rewards, done, info = env.step(acts)
            for aid in env.agent_ids:
                agents[aid].store_transition(
                    rewards[aid] / config.REWARD_SCALE, done)
                if agents[aid].buffer_full():
                    agents[aid].update_from_buffer()
            obs = nobs; ep_r += info["r_global"]
        for aid in env.agent_ids:
            agents[aid].update_from_buffer()
        log.append(ep_r)
        if verbose and ep % 200 == 0:
            print(f"  [GNN] Ep {ep:5d}/{num_episodes}  "
                  f"AvgR={float(sum(log[-200:])/200):10.0f}")
    return agents, log


# =======================================================
# GNN checkpoint helpers
# =======================================================

def save_gnn_agents(agents, tag="gnn"):
    for aid, a in agents.items():
        a.save(os.path.join(config.CHECKPOINT_DIR, tag, f"{aid}.pt"))
    print(f"  Saved {len(agents)} GNN agents -> {config.CHECKPOINT_DIR}/{tag}/")


def load_gnn_agents(agents, tag="gnn") -> bool:
    for aid, a in agents.items():
        p = os.path.join(config.CHECKPOINT_DIR, tag, f"{aid}.pt")
        if not os.path.exists(p): return False
        try: a.load(p)
        except Exception: return False
    print(f"  Loaded {len(agents)} GNN agents <- {config.CHECKPOINT_DIR}/{tag}/")
    return True


# =======================================================
# Demo mode
# =======================================================

def run_demo(env, ql_agents):
    print("\n" + "="*62)
    print("  LIVE DEMO — Carbon-Aware Supply Chain MARL")
    print("="*62)
    MODE_LABEL = {0: "road ", 1: "rail✦", 2: "air✈ "}

    for ep in range(1, config.DEMO_EPISODES + 1):
        obs  = env.reset(); done = False
        ep_cost = ep_em = ep_met = ep_total = 0.0
        print(f"{'-'*62}\n  Episode {ep}\n{'-'*62}")
        while not done:
            step = env._step_count + 1
            acts = {aid: ql_agents[aid].select_action_greedy(obs[aid])
                    for aid in env.agent_ids}
            for aid in env.agent_ids:
                m = acts[aid]; tier = "S->DC" if "S_D" in aid else "DC->R"
                road_ok = obs[aid].get("_road_ok", True)
                rail_ok = obs[aid].get("_rail_ok", True)
                print(f"  Step {step:2d} | {tier}  chose {MODE_LABEL[m]}  | "
                      f"road={'OK' if road_ok else 'NO'}  rail={'OK' if rail_ok else 'NO'}")
            obs, rewards, done, info = env.step(acts)
            ep_cost += info["cost"]; ep_em += info["emissions"]
            ep_met  += info["demand_met"]; ep_total += info["demand_total"]
            for ev in [e for e in env.disruption_log if e["step"]==env._step_count]:
                icon = "🔴 DISRUPTED" if ev["event"]=="DISRUPTED" else "🟢 RECOVERED"
                dur  = f" (lasts {ev['duration']} steps)" if ev["event"]=="DISRUPTED" else ""
                print(f"         *** {icon}: {ev['edge']} [{ev['mode']}]{dur}")
        svc = ep_met / ep_total * 100 if ep_total else 0.0
        print(f"\n  Episode {ep} — Cost:{ep_cost:,.0f}  Em:{ep_em:,.0f}"
              f"  Svc:{svc:.1f}%\n")

    plot_network_snapshot(env, out="outputs/network_snapshot.png",
                          title="Network State (end of demo)")
    plot_disruption_timeline(env.disruption_log,
                             out="outputs/disruption_timeline.png")
    print("  Demo complete. Plots -> ./outputs/")


# =======================================================
# Main
# =======================================================

def main():
    demo_only         = "--demo"              in sys.argv
    force_retrain     = "--force-retrain"     in sys.argv
    skip_ppo          = "--skip-ppo"          in sys.argv
    skip_gnn          = "--skip-gnn"          in sys.argv
    skip_dqn          = "--skip-dqn"          in sys.argv
    include_no_carbon = "--no-carbon"         in sys.argv
    run_experiments   = "--run-experiments"   in sys.argv
    fast_experiments  = "--fast-experiments"  in sys.argv

    print("=" * 65)
    print("  MARL Carbon-Aware Supply Chain Simulation — GNN-MAPPO Edition")
    print("=" * 65)

    set_seed(config.RANDOM_SEED)
    os.makedirs("outputs",             exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    env = SupplyChainEnv(seed=config.RANDOM_SEED)

    print(f"\nNetwork : {config.NUMBER_OF_SUPPLIERS}S + "
          f"{config.NUMBER_OF_DISTRIBUTION_CENTERS}DC + "
          f"{config.NUMBER_OF_RETAILERS}R  |  "
          f"{env.num_agents} tier-agents: {env.agent_ids}")
    print(f"Actions : 0=road  1=rail(eco)  2=air(emergency)")
    print(f"Train   : {config.NUM_TRAIN_EPISODES} ep x {config.EPISODE_LENGTH} steps  "
          f"|  carbon_w={config.CARBON_WEIGHT}  svc_w={config.SERVICE_PENALTY_WEIGHT}")
    print(f"Torch   : {'OK available' if TORCH_AVAILABLE else 'NO not installed'}")
    print(f"Disruptions: 5 types  lambda={config.DISRUPTION_PROBABILITY}\n")

    curves = {}

    # -- Q-Learning -----------------------------------------------
    print("-- Q-Learning --------------------------------------------------")
    ql_agents = build_rl_agents(env)
    if (not force_retrain) and load_all_agents(ql_agents, tag="ql"):
        print("  (use --force-retrain to retrain)")
    else:
        t0 = time.time()
        ql_agents, ql_r = train_ql_agents(env, ql_agents, verbose=True)
        print(f"  Finished in {time.time()-t0:.1f}s")
        save_all_agents(ql_agents, tag="ql")
        curves["Q-Learning"] = ql_r

    # -- Flat PPO -------------------------------------------------
    ppo_agents = None
    if TORCH_AVAILABLE and not skip_ppo:
        print("\n-- Flat-PPO (MLP) ----------------------------------------------")
        ppo_agents = build_ppo_agents(env)
        if (not force_retrain) and load_all_agents(ppo_agents, tag="ppo"):
            print("  (use --force-retrain to retrain)")
        else:
            t0 = time.time()
            ppo_agents, ppo_r = train_ppo_agents(env, ppo_agents, verbose=True)
            print(f"  Finished in {time.time()-t0:.1f}s")
            save_all_agents(ppo_agents, tag="ppo")
            curves["Flat-PPO"] = ppo_r

    # -- GNN-MAPPO ------------------------------------------------
    gnn_agents = None
    if TORCH_AVAILABLE and not skip_gnn:
        print("\n-- GNN-MAPPO (SupplyChainGAT + CTDE) --------------------------")
        gnn_agents = build_gnn_agents(env)
        if (not force_retrain) and load_gnn_agents(gnn_agents, tag="gnn"):
            print("  (use --force-retrain to retrain)")
        else:
            t0 = time.time()
            gnn_agents, gnn_r = train_gnn_agents(env, gnn_agents, verbose=True)
            print(f"  Finished in {time.time()-t0:.1f}s")
            save_gnn_agents(gnn_agents, tag="gnn")
            curves["GNN-MAPPO"] = gnn_r

    # -- DQN baseline ---------------------------------------------
    dqn_agents = None
    if TORCH_AVAILABLE and not skip_dqn:
        print("\n-- DQN Baseline (single-agent per tier) ----------------------")
        dqn_agents = build_dqn_agents(env)
        if (not force_retrain) and load_all_agents(dqn_agents, tag="dqn"):
            print("  (use --force-retrain to retrain)")
        else:
            t0 = time.time()
            dqn_agents, dqn_r = train_dqn_agents(env, dqn_agents, verbose=True)
            print(f"  Finished in {time.time()-t0:.1f}s")
            save_all_agents(dqn_agents, tag="dqn")
            curves["DQN"] = dqn_r

    # -- MARL w/o Carbon (GNN-MAPPO, carbon_weight=0) --------------
    no_carbon_agents = None
    if TORCH_AVAILABLE and include_no_carbon and not skip_gnn:
        print("\n-- MARL w/o Carbon (GNN-MAPPO, w3=0) -------------------------")
        env_nc = SupplyChainEnv(seed=config.RANDOM_SEED, carbon_weight=0.0)
        no_carbon_agents = build_gnn_agents(env_nc)
        if (not force_retrain) and load_gnn_agents(no_carbon_agents, tag="no_carbon"):
            print("  (use --force-retrain to retrain)")
        else:
            t0 = time.time()
            no_carbon_agents, nc_r = train_gnn_agents(
                env_nc, no_carbon_agents, verbose=True)
            print(f"  Finished in {time.time()-t0:.1f}s")
            save_gnn_agents(no_carbon_agents, tag="no_carbon")
            curves["NO-CARBON"] = nc_r

    # -- Training curve plot ---------------------------------------
    if curves:
        plot_training_curves(curves)

    # -- Network snapshot ------------------------------------------
    print("\n-- Visualisations ----------------------------------------------")
    plot_network_snapshot(env, title="Supply Chain Network — Post-Training")

    if demo_only:
        run_demo(env, ql_agents)
        return

    # -- Single-seed evaluation (quick comparison table) -----------
    print("\n-- Single-seed Evaluation ---------------------------------------")
    results = evaluate_all_policies(
        trained_ql_agents        = ql_agents,
        trained_ppo_agents       = ppo_agents,
        trained_gnn_agents       = gnn_agents,
        trained_dqn_agents       = dqn_agents,
        trained_no_carbon_agents = no_carbon_agents,
        num_eval_episodes        = config.NUM_EVAL_EPISODES,
        seed                     = config.RANDOM_SEED,
    )
    print_comparison_table(results)
    plot_eval_comparison(results)

    # -- Multi-seed evaluation (IEEE-quality, 5 seeds) -------------
    print("\n-- Multi-seed Evaluation (5 seeds, 95% CI) ---------------------")
    ms_results = evaluate_all_multiseed(
        trained_ql_agents        = ql_agents,
        trained_ppo_agents       = ppo_agents,
        trained_gnn_agents       = gnn_agents,
        trained_dqn_agents       = dqn_agents,
        trained_no_carbon_agents = no_carbon_agents,
        seeds                    = [config.RANDOM_SEED + i for i in range(5)],
        n_per_seed               = config.NUM_EVAL_EPISODES,
    )

    # -- Wilcoxon significance test --------------------------------
    if "GNN-MAPPO" in ms_results:
        print_significance_table(ms_results, reference_policy="GNN-MAPPO")

    # -- Paper figures ---------------------------------------------
    print("\n-- Generating Paper Figures -------------------------------------")
    plot_ci_comparison(ms_results)
    plot_pareto_frontier(ms_results)

    # -- Attention heatmap (GAT encoder only) ----------------------
    if gnn_agents and TORCH_AVAILABLE:
        obs_snap = env.reset()
        first_aid = env.agent_ids[0]
        plot_attention_heatmap(gnn_agents[first_aid], obs_snap[first_aid])

    # Disruption timeline
    env2 = SupplyChainEnv(seed=config.RANDOM_SEED + 7)
    obs  = env2.reset(); done = False
    while not done:
        acts = {aid: ql_agents[aid].select_action_greedy(obs[aid])
                for aid in env2.agent_ids}
        obs, _, done, _ = env2.step(acts)
    plot_disruption_timeline(env2.disruption_log)

    # -- Summary ---------------------------------------------------
    print("\n-- Results Summary ----------------------------------------------")
    print("  Policy      Cost±CI           Emissions±CI        Svc±CI%")
    print("  " + "-"*62)
    for pol, m in ms_results.items():
        c  = m["total_cost"];      e  = m["total_emissions"]
        s  = m["service_level"]
        print(f"  {pol:<12} "
              f"{c['mean']:>8.0f}±{c['ci95']:>5.0f}   "
              f"{e['mean']:>9.0f}±{e['ci95']:>5.0f}   "
              f"{s['mean']:>5.1f}±{s['ci95']:.1f}%")

    # -- Ablation experiments (optional, slow) ----------------------
    if run_experiments or fast_experiments:
        from experiments import run_all_experiments
        from utils import (plot_disruption_severity_curves,
                           plot_scalability_analysis,
                           plot_reward_ablation,
                           plot_gnn_arch_comparison)
        exp_results = run_all_experiments(fast=(fast_experiments and not run_experiments))

        print("\n-- Experiment Figures ------------------------------------------")
        if exp_results.get("severity"):
            plot_disruption_severity_curves(exp_results["severity"])
        if exp_results.get("scalability"):
            plot_scalability_analysis(exp_results["scalability"])
        if exp_results.get("reward_abl"):
            plot_reward_ablation(exp_results["reward_abl"])
        if exp_results.get("arch_abl"):
            plot_gnn_arch_comparison(exp_results["arch_abl"])

    print("\n-- Output Files -------------------------------------------------")
    files = ["outputs/training_curves.png",
             "outputs/eval_comparison.png",
             "outputs/ci_comparison.png",
             "outputs/pareto_frontier.png",
             "outputs/network_snapshot.png",
             "outputs/disruption_timeline.png",
             "outputs/attention_heatmap.png",
             "outputs/experiments/disruption_severity.json",
             "outputs/experiments/scalability.json",
             "outputs/experiments/reward_ablation.json",
             "outputs/experiments/gnn_arch_ablation.json"]
    for f in files:
        mark = "OK" if os.path.exists(f) else "--"
        print(f"  {mark}  {f}")


if __name__ == "__main__":
    main()
