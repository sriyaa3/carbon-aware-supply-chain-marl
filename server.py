"""
server.py — FastAPI backend for the Control Tower dashboard.
Merged: claude based project (full simulation loop)
Added : /carbon/step, /carbon/compare, /carbon/ledger endpoints (ISO 14083 novelty)

Start:  python server.py
"""

import threading, time, sys, os
from typing import List, Dict, Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, os.path.dirname(__file__))
import config
from environment import SupplyChainEnv
from agents      import (build_rl_agents, load_all_agents,
                          build_baseline_agents, patch_baseline_obs,
                          TabularQLearningAgent, TORCH_AVAILABLE)
from training    import train_ql_agents
from utils       import set_seed
from evaluation  import evaluate_policy
if TORCH_AVAILABLE:
    from gnn_agent import build_gnn_agents
else:
    build_gnn_agents = None

app = FastAPI(title="Supply Chain MARL API — Carbon Edition")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def _start_sim_thread():
    t = threading.Thread(target=_sim_loop, daemon=True)
    t.start()

# ── Shared state ──────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    "step": 0, "episode": 0,
    "cost": 0.0, "emissions": 0.0,
    "demand_met": 0.0, "demand_total": 1.0,
    "service_level": 0.0,
    "cumulative_cost": 0.0, "cumulative_emissions": 0.0,
    # Carbon deposit (ISO 14083)
    "carbon_step_kg":        0.0,
    "carbon_cumulative_kg":  0.0,
    "carbon_cumulative_inr": 0.0,
    "carbon_by_mode":        {"road": 0.0, "rail": 0.0, "air": 0.0},
    "carbon_history_kg":     [],
    "carbon_cumulative_history": [],
    "carbon_comparison":     None,   # filled on first load
    # Map data
    "all_edges":     [],
    "active_edges":  [],
    "reroute_events": [],
    # Sparklines
    "history_cost":      [],
    "history_emissions": [],
    "history_service":   [],
    # Node state
    "node_state": {},
    # Control
    "policy":  "ql",
    "paused":  False,
    "speed":   1.5,
    "running": True,
    "status":  "Initialising...",
    "episode_done": False,
    "actions": {},
    # Settings (adjustable via /settings endpoint)
    "carbon_credit_price_inr": config.CARBON_CREDIT_PRICE_INR,
    "shipment_weight_tonnes":  config.DEFAULT_SHIPMENT_WEIGHT_TONNES,
}

# ── Geo helper ────────────────────────────────────────────────────
def _geo(node: str) -> Dict:
    return config.GEO_NODES.get(node,
        {"city": node, "lat": 20.0, "lon": 78.0, "role": "unknown"})

# ── Build map payloads ────────────────────────────────────────────
def _all_edges(env) -> List[Dict]:
    G    = env.get_graph_snapshot()
    seen = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        pair = (u, v)
        if pair not in seen:
            seen[pair] = {"available": d["available"], "mode": d["mode"],
                          "carbon_mult": d["carbon_multiplier"],
                          "is_primary": d.get("is_primary", True),
                          "label": d.get("route_label", f"{u}->{v}"),
                          "capacity": d["capacity"]}
        if not d["available"]:
            seen[pair]["available"]   = False
            seen[pair]["carbon_mult"] = d["carbon_multiplier"]

    edges = []
    for (u, v), info in seen.items():
        gu, gv = _geo(u), _geo(v)
        edges.append({
            "from_node": u, "to_node": v,
            "from_city": gu["city"], "to_city": gv["city"],
            "lat1": gu["lat"], "lon1": gu["lon"],
            "lat2": gv["lat"], "lon2": gv["lon"],
            "available": info["available"], "is_primary": info["is_primary"],
            "label": info["label"], "carbon_mult": info["carbon_mult"],
            "status": "disrupted" if not info["available"] else "available",
        })
    return edges


def _active_edges(env, actions: Dict[str, int]) -> tuple:
    G = env.get_graph_snapshot()
    used = []; events = []
    for aid, mode_idx in actions.items():
        chosen_mode = config.MODE_LIST[mode_idx % config.N_MODES]
        tier_pairs  = env._tier_mode_edges.get(aid, {})
        for (u, v), modes in tier_pairs.items():
            primary_disrupted = False
            if chosen_mode in modes:
                k = modes[chosen_mode]
                if not G[u][v][k]["available"]:
                    primary_disrupted = True
            used_mode = used_key = None
            if chosen_mode in modes and G[u][v][modes[chosen_mode]]["available"]:
                used_mode = chosen_mode; used_key = modes[chosen_mode]
            else:
                for m, k in modes.items():
                    if G[u][v][k]["available"]:
                        used_mode = m; used_key = k; break
            if used_key is None: continue
            edge_data = G[u][v][used_key]
            gu, gv    = _geo(u), _geo(v)
            used.append({
                "from_node": u, "to_node": v,
                "from_city": gu["city"], "to_city": gv["city"],
                "lat1": gu["lat"], "lon1": gu["lon"],
                "lat2": gv["lat"], "lon2": gv["lon"],
                "mode": used_mode, "is_primary": edge_data.get("is_primary", True),
                "rerouted": primary_disrupted,
                "label": edge_data.get("route_label", f"{u}->{v}"),
            })
            if primary_disrupted:
                events.append({
                    "step": env._step_count, "type": "reroute",
                    "from_city": gu["city"], "to_city": gv["city"],
                    "orig_mode": chosen_mode, "used_mode": used_mode,
                    "msg": (f"Rerouted: {gu['city']} -> {gv['city']} "
                            f"({chosen_mode} disrupted -> using {used_mode})")
                })
    return used, events


def _node_state(env) -> Dict[str, Dict]:
    G = env.get_graph_snapshot()
    return {
        n: {"city": G.nodes[n].get("city", n), "role": d["role"],
            "inventory": round(d["inventory"], 1),
            "lat": G.nodes[n].get("lat", _geo(n)["lat"]),
            "lon": G.nodes[n].get("lon", _geo(n)["lon"])}
        for n, d in G.nodes(data=True)
    }


# ── Carbon comparison (runs once at startup) ──────────────────────
def _build_carbon_comparison(ql_agents, gnn_agents=None):
    """Evaluate all policies and compute carbon deposit comparison."""
    policies = ["cost", "carbon", "random", "ql"]
    if gnn_agents is not None:
        policies.append("gnn")

    comparison = {}
    for policy in policies:
        env = SupplyChainEnv(seed=config.RANDOM_SEED + 99)
        if policy == "ql":
            agents = ql_agents
        elif policy == "gnn":
            agents = gnn_agents
        else:
            agents = build_baseline_agents(env, policy)
        greedy = policy in ("ql", "gnn")
        m = evaluate_policy(env, agents, n=10, greedy=greedy)
        comparison[policy.upper()] = {
            "mean_deposit_kg":  m.get("carbon_deposit_kg", 0),
            "mean_sim_cost":    m.get("total_cost", 0),
            "service_level":    m.get("service_level", 0),
            "mean_deposit_inr": m.get("carbon_deposit_inr", 0),
        }

    # Compute savings vs COST baseline
    cost_base = comparison.get("COST", {}).get("mean_deposit_kg", 1.0)
    for pol, data in comparison.items():
        dep = data["mean_deposit_kg"]
        saved_kg  = cost_base - dep
        saved_pct = (saved_kg / cost_base * 100) if cost_base > 0 else 0.0
        data["saved_vs_cost_kg"]  = round(saved_kg,  2)
        data["saved_vs_cost_pct"] = round(saved_pct, 1)

    return comparison


# ── Simulation thread ─────────────────────────────────────────────
def _sim_loop():
    set_seed(config.RANDOM_SEED)

    env       = SupplyChainEnv(seed=config.RANDOM_SEED)
    ql_agents = build_rl_agents(env)

    with _lock:
        _state["status"] = "Loading checkpoint..."

    if not load_all_agents(ql_agents, tag="ql"):
        with _lock:
            _state["status"] = "Training (first run ~60s)..."
        ql_agents, _ = train_ql_agents(env, ql_agents, verbose=False)
        from agents import save_all_agents
        save_all_agents(ql_agents, tag="ql")

    # ── Load GNN-MAPPO checkpoint ─────────────────────────────────
    gnn_agents = None
    if TORCH_AVAILABLE and build_gnn_agents is not None:
        try:
            gnn_agents = build_gnn_agents(env)
            loaded = 0
            for aid, agent in gnn_agents.items():
                pt_path = os.path.join(config.CHECKPOINT_DIR, "gnn", f"{aid}.pt")
                if os.path.exists(pt_path):
                    agent.load(pt_path)
                    loaded += 1
            if loaded == 0:
                print("  [GNN] No checkpoints found — GNN-MAPPO will use random weights")
            else:
                print(f"  [GNN] Loaded {loaded} GNN-MAPPO checkpoints")
        except Exception as e:
            print(f"  [GNN] Warning: could not load GNN agents: {e}")
            gnn_agents = None

    # ── Pre-seed map from config (shows routes immediately at startup) ─
    env.reset()
    with _lock:
        _state["all_edges"]  = _all_edges(env)
        _state["node_state"] = _node_state(env)

    # Build carbon comparison (runs evaluation episodes, ~5-10s)
    with _lock:
        _state["status"] = "Building carbon comparison..."
    try:
        comparison = _build_carbon_comparison(ql_agents, gnn_agents)
        with _lock:
            _state["carbon_comparison"] = comparison
    except Exception as e:
        print(f"  [carbon comparison] warning: {e}")

    def _agents(policy, env):
        if policy == "ql":
            return ql_agents, False
        if policy == "gnn" and gnn_agents is not None:
            return gnn_agents, False
        return build_baseline_agents(env, policy), True

    episode = 0
    with _lock:
        _state["status"] = "Running"

    while True:
        with _lock:
            if not _state["running"]: break
            policy = _state["policy"]

        episode += 1
        ep_env  = SupplyChainEnv(seed=config.RANDOM_SEED + episode)
        agents, patch = _agents(policy, ep_env)
        obs      = ep_env.reset()
        cum_cost = cum_em = cum_carbon_kg = 0.0
        done     = False

        while not done:
            with _lock:
                if not _state["running"]: break
                paused = _state["paused"]; speed = _state["speed"]
            if paused:
                time.sleep(0.2); continue

            if patch:
                obs = patch_baseline_obs(ep_env, obs)

            actions = {
                aid: (
                    agents[aid].select_action_greedy(obs[aid])
                    if isinstance(agents[aid], TabularQLearningAgent)
                    else agents[aid].select_action(obs[aid])
                )
                for aid in ep_env.agent_ids
            }

            all_e = _all_edges(ep_env)
            ns    = _node_state(ep_env)

            obs, rewards, done, info = ep_env.step(actions)

            active_e, reroute_evts = _active_edges(ep_env, actions)

            cum_cost      += info["cost"]
            cum_em        += info["emissions"]
            step_carbon_kg = info["carbon_deposit"].total_kg
            cum_carbon_kg += step_carbon_kg
            svc = (info["demand_met"] / info["demand_total"] * 100
                   if info["demand_total"] else 0.0)

            disruption_evts = [e for e in ep_env.disruption_log
                               if e["step"] == ep_env._step_count]
            action_names = {aid: config.MODE_LIST[actions[aid] % config.N_MODES]
                            for aid in ep_env.agent_ids}

            with _lock:
                _state.update({
                    "step": ep_env._step_count, "episode": episode,
                    "cost": round(info["cost"], 2),
                    "emissions": round(info["emissions"], 2),
                    "service_level": round(svc, 1),
                    "cumulative_cost": round(cum_cost, 2),
                    "cumulative_emissions": round(cum_em, 2),
                    "carbon_step_kg": round(step_carbon_kg, 3),
                    "carbon_cumulative_kg": round(cum_carbon_kg, 3),
                    "carbon_cumulative_inr": round(cum_carbon_kg / 1000.0 * _state["carbon_credit_price_inr"], 2),
                    "carbon_by_mode": info["carbon_deposit"].by_mode,
                    "all_edges":     all_e,
                    "active_edges":  active_e,
                    "node_state":    ns,
                    "actions":       action_names,
                    "episode_done":  done,
                    "status": f"Ep {episode}  Step {ep_env._step_count}/{config.EPISODE_LENGTH}",
                })
                _state["history_cost"].append(round(info["cost"], 2))
                _state["history_emissions"].append(round(info["emissions"], 2))
                _state["history_service"].append(round(svc, 1))
                _state["carbon_history_kg"].append(round(step_carbon_kg, 3))
                _state["carbon_cumulative_history"].append(round(cum_carbon_kg, 3))
                for lst in ["history_cost","history_emissions","history_service",
                            "carbon_history_kg","carbon_cumulative_history"]:
                    _state[lst] = _state[lst][-200:]

                all_events = disruption_evts + reroute_evts
                _state["reroute_events"].extend(all_events)
                _state["reroute_events"] = _state["reroute_events"][-60:]

            time.sleep(max(0.05, 1.0 / max(0.1, speed)))


# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/metrics")
def get_metrics():
    with _lock:
        return {
            "step": _state["step"], "episode": _state["episode"],
            "cost": _state["cost"], "emissions": _state["emissions"],
            "service_level": _state["service_level"],
            "cumulative_cost": _state["cumulative_cost"],
            "cumulative_emissions": _state["cumulative_emissions"],
            "all_edges":  _state["all_edges"],
            "active_edges": _state["active_edges"],
            "node_state": _state["node_state"],
            "actions":    _state["actions"],
            "reroute_events": _state["reroute_events"][-15:],
            "history_cost":      _state["history_cost"][-60:],
            "history_emissions": _state["history_emissions"][-60:],
            "history_service":   _state["history_service"][-60:],
            "status": _state["status"], "policy": _state["policy"],
            "paused": _state["paused"],
        }


@app.get("/carbon/step")
def carbon_step():
    """Live carbon deposit for the current step + cumulative episode total."""
    with _lock:
        return {
            "step":              _state["step"],
            "step_kg":           _state["carbon_step_kg"],
            "cumulative_kg":     _state["carbon_cumulative_kg"],
            "cumulative_inr":    _state["carbon_cumulative_inr"],
            "by_mode":           _state["carbon_by_mode"],
            "history_kg":        _state["carbon_history_kg"][-60:],
            "cumulative_history": _state["carbon_cumulative_history"][-60:],
        }


@app.get("/carbon/compare")
def carbon_compare():
    """Policy comparison: carbon deposit + cost for all 4 policies."""
    with _lock:
        return {"comparison": _state["carbon_comparison"]}


@app.get("/carbon/ledger")
def carbon_ledger():
    """Full per-step carbon deposit log for the current episode."""
    with _lock:
        return {
            "history_kg": _state["carbon_history_kg"],
            "cumulative_history": _state["carbon_cumulative_history"],
        }


@app.get("/health")
def health():
    return {"status": "ok"}


class ControlRequest(BaseModel):
    action: str
    value:  Optional[Any] = None


@app.post("/control")
def control(req: ControlRequest):
    with _lock:
        if   req.action == "pause":      _state["paused"] = True
        elif req.action == "resume":     _state["paused"] = False
        elif req.action == "set_policy":
            _state["policy"] = req.value; _state["paused"] = False
        elif req.action == "set_speed":  _state["speed"] = float(req.value)
        elif req.action == "reset":
            for k in ["history_cost","history_emissions","history_service",
                      "reroute_events","carbon_history_kg","carbon_cumulative_history"]:
                _state[k] = []
            _state["cumulative_cost"] = _state["cumulative_emissions"] = 0.0
            _state["carbon_cumulative_kg"] = _state["carbon_cumulative_inr"] = 0.0
    return {"status": "ok"}


class SettingsRequest(BaseModel):
    carbon_credit_price_inr: Optional[float] = None
    shipment_weight_tonnes:  Optional[float] = None


@app.post("/settings")
def update_settings(req: SettingsRequest):
    """Update carbon credit price or shipment weight for live recalculation."""
    with _lock:
        if req.carbon_credit_price_inr is not None:
            _state["carbon_credit_price_inr"] = req.carbon_credit_price_inr
        if req.shipment_weight_tonnes is not None:
            _state["shipment_weight_tonnes"] = req.shipment_weight_tonnes
    return {"status": "ok"}


if __name__ == "__main__":
    t = threading.Thread(target=_sim_loop, daemon=True)
    t.start()
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, log_level="warning")
