"""
environment.py — Merged supply chain MARL environment.

Sources:
  - pjt-2 final        : GNN graph tensor support (_build_graph_tensors, _all_obs)
  - claude based project: 5 disruption types, configurable carbon_weight
  - New                 : ISO 14083 CarbonLedger integration

ACTION SPACE = {0:road, 1:rail, 2:air}  — 3 actions per tier agent.
"""

import numpy as np
import networkx as nx
from collections import defaultdict
from typing import Dict, List, Tuple, Any

import config
from utils import build_supply_chain_graph, build_geo_supply_chain_graph, EpisodeMetrics
from carbon_calculator import CarbonCalculator, CarbonLedger

EdgeKey  = Tuple[str, str, int]
AgentObs = Dict[str, Any]

_calc = CarbonCalculator()   # module-level singleton


class SupplyChainEnv:

    TIER_DEFS = [
        ("supplier", "dc",       "tier_S_D"),
        ("dc",       "retailer", "tier_D_R"),
    ]
    OBS_SIZE = 10

    def __init__(self, seed: int = config.RANDOM_SEED,
                 disruption_rate: float = config.DISRUPTION_PROBABILITY,
                 carbon_weight:   float = config.CARBON_WEIGHT):
        self.rng             = np.random.default_rng(seed)
        self.metrics         = EpisodeMetrics()
        self.carbon_ledger   = CarbonLedger()
        self._graph: nx.MultiDiGraph = None
        self._step_count     = 0
        self.disruption_log: List[Dict] = []
        self.disruption_rate = disruption_rate
        self.carbon_weight   = carbon_weight
        self._build()

    # Public API

    def reset(self) -> Dict[str, AgentObs]:
        for n, d in self._graph.nodes(data=True):
            d["inventory"]             = config.INITIAL_INVENTORY
            d["demand_multiplier"]     = 1.0
            d["node_disruption_timer"] = 0
        for u, v, k, d in self._graph.edges(keys=True, data=True):
            d["available"]         = True
            d["disruption_timer"]  = 0
            d["carbon_multiplier"] = 1.0
            if "orig_cap" in d:
                d["capacity"] = d["orig_cap"]
        self.metrics.reset()
        self.carbon_ledger.reset()
        self._step_count    = 0
        self.disruption_log = []
        return self._all_obs()

    def step(self, actions: Dict[str, int]):
        self._step_count += 1
        self._restock_suppliers()
        self._step_disruptions()
        demands = self._generate_demands()

        cost, emissions, demand_met, demand_total, local_r, step_dep = \
            self._execute_actions(actions, demands)

        self.carbon_ledger.record(step_dep)

        r_global = -(
            cost
            + self.carbon_weight            * emissions
            + config.SERVICE_PENALTY_WEIGHT * max(0.0, demand_total - demand_met)
        )

        w = config.LOCAL_REWARD_WEIGHT
        rewards = {
            aid: (1 - w) * r_global + w * local_r.get(aid, r_global)
            for aid in self.agent_ids
        }

        self.metrics.record_step(cost, emissions, demand_met, demand_total)
        obs  = self._all_obs()
        done = self._step_count >= config.EPISODE_LENGTH
        info = dict(cost=cost, emissions=emissions,
                    demand_met=demand_met, demand_total=demand_total,
                    r_global=r_global,
                    carbon_deposit=step_dep,
                    carbon_ledger=self.carbon_ledger)
        return obs, rewards, done, info

    # Build

    def _build(self):
        if config.USE_GEO_ROUTES:
            self._graph = build_geo_supply_chain_graph()
        else:
            self._graph = build_supply_chain_graph(
                config.NUMBER_OF_SUPPLIERS,
                config.NUMBER_OF_DISTRIBUTION_CENTERS,
                config.NUMBER_OF_RETAILERS,
                self.rng)
        role = nx.get_node_attributes(self._graph, "role")

        self._tier_pairs: Dict[str, List[Tuple[str, str]]] = {}
        self._tier_mode_edges: Dict[str, Dict[Tuple, Dict[str, int]]] = {}
        for src_role, dst_role, tid in self.TIER_DEFS:
            pairs: Dict[Tuple, Dict[str, int]] = {}
            for u, v, k, d in self._graph.edges(keys=True, data=True):
                if role.get(u) == src_role and role.get(v) == dst_role:
                    pairs.setdefault((u, v), {})[d["mode"]] = k
            self._tier_pairs[tid]      = list(pairs.keys())
            self._tier_mode_edges[tid] = pairs

        self.agent_ids          = [t[2] for t in self.TIER_DEFS if t[2] in self._tier_pairs]
        self.agent_action_sizes = {aid: config.N_MODES for aid in self.agent_ids}
        self.agent_edge_groups: Dict[str, List[EdgeKey]] = {}
        for src_role, dst_role, tid in self.TIER_DEFS:
            if tid in self._tier_pairs:
                self.agent_edge_groups[tid] = [
                    (u, v, k)
                    for (u, v), modes in self._tier_mode_edges[tid].items()
                    for k in modes.values()
                ]

    # Supplier restock

    def _restock_suppliers(self):
        for n, d in self._graph.nodes(data=True):
            if d["role"] == "supplier":
                qty = max(0.0, config.SUPPLIER_RESTOCK_AMOUNT
                          + self.rng.normal(0, config.SUPPLIER_RESTOCK_NOISE_STD))
                d["inventory"] = min(config.MAX_INVENTORY, d["inventory"] + qty)

    # Disruptions — 5 typed categories

    def _pick_disruption_type(self) -> str:
        weights = config.DISRUPTION_TYPE_WEIGHTS
        types   = list(weights.keys())
        probs   = [weights[t] for t in types]
        return types[self.rng.choice(len(types), p=probs)]

    def _step_disruptions(self):
        for u, v, k, data in self._graph.edges(keys=True, data=True):
            if data["disruption_timer"] > 0:
                data["disruption_timer"] -= 1
                if data["disruption_timer"] == 0:
                    data["available"]         = True
                    data["carbon_multiplier"] = 1.0
                    data["capacity"]          = data.get("orig_cap", data["capacity"])
                    self.metrics.record_disruption_end((u, v, k))
                    self.disruption_log.append(dict(
                        step=self._step_count, edge=f"{u}->{v}", mode=data["mode"],
                        event="RECOVERED", disruption_type=data.get("disruption_type", "link_closure")))

        for n, nd in self._graph.nodes(data=True):
            if nd.get("node_disruption_timer", 0) > 0:
                nd["node_disruption_timer"] -= 1
                if nd["node_disruption_timer"] == 0:
                    for _, _, k2, ed in self._graph.out_edges(n, keys=True, data=True):
                        if ed.get("disruption_type") == "facility_outage":
                            ed["capacity"] = ed.get("orig_cap", ed["capacity"])
                            ed["available"] = True; ed["disruption_timer"] = 0
                            ed.pop("disruption_type", None)
                    self.disruption_log.append(dict(
                        step=self._step_count, edge=f"{n}->*", mode="all",
                        event="RECOVERED", disruption_type="facility_outage"))
            if nd.get("demand_multiplier", 1.0) != 1.0 and nd.get("demand_spike_timer", 0) > 0:
                nd["demand_spike_timer"] -= 1
                if nd["demand_spike_timer"] == 0:
                    nd["demand_multiplier"] = 1.0

        if self.rng.random() >= self.disruption_rate:
            return
        dtype = self._pick_disruption_type()
        dur   = int(self.rng.integers(config.DISRUPTION_DURATION_MIN,
                                      config.DISRUPTION_DURATION_MAX + 1))
        if   dtype == "link_closure":    self._disrupt_link_closure(dur)
        elif dtype == "facility_outage": self._disrupt_facility_outage(dur)
        elif dtype == "fleet_breakdown": self._disrupt_fleet_breakdown(dur)
        elif dtype == "demand_spike":    self._disrupt_demand_spike(dur)
        elif dtype == "port_congestion": self._disrupt_port_congestion(dur)

    def _disrupt_link_closure(self, dur):
        cands = [(u,v,k,d) for u,v,k,d in self._graph.edges(keys=True,data=True)
                 if d["available"] and d["disruption_timer"]==0]
        if not cands: return
        u,v,k,data = cands[self.rng.integers(len(cands))]
        data["orig_cap"]=data["capacity"]; data["disruption_timer"]=dur
        data["available"]=False; data["carbon_multiplier"]=config.DISRUPTION_CARBON_MULTIPLIER
        data["capacity"]=max(1,int(data["capacity"]*(1-config.DISRUPTION_CAPACITY_REDUCTION)))
        data["disruption_type"]="link_closure"
        self.metrics.record_disruption_start((u,v,k))
        self.disruption_log.append(dict(step=self._step_count,edge=f"{u}->{v}",
            mode=data["mode"],event="DISRUPTED",disruption_type="link_closure",duration=dur))

    def _disrupt_facility_outage(self, dur):
        eligible=[n for n,d in self._graph.nodes(data=True)
                  if d["role"] in ("supplier","dc") and d.get("node_disruption_timer",0)==0]
        if not eligible: return
        node=str(self.rng.choice(eligible))
        self._graph.nodes[node]["node_disruption_timer"]=dur
        for _,_,k2,ed in self._graph.out_edges(node,keys=True,data=True):
            if ed.get("disruption_timer",0)==0:
                ed["orig_cap"]=ed["capacity"]; ed["capacity"]=1; ed["available"]=False
                ed["disruption_timer"]=dur; ed["disruption_type"]="facility_outage"
                ed["carbon_multiplier"]=config.DISRUPTION_CARBON_MULTIPLIER
        self.disruption_log.append(dict(step=self._step_count,edge=f"{node}->*",mode="all",
            event="DISRUPTED",disruption_type="facility_outage",duration=dur))

    def _disrupt_fleet_breakdown(self, dur):
        tier=str(self.rng.choice(self.agent_ids))
        pairs=self._tier_pairs.get(tier,[])
        if not pairs: return
        n_break=max(1,len(pairs)//2)
        chosen=[pairs[i] for i in self.rng.choice(len(pairs),size=n_break,replace=False)]
        for (u,v) in chosen:
            for mode,k in self._tier_mode_edges.get(tier,{}).get((u,v),{}).items():
                ed=self._graph[u][v][k]
                if ed["available"] and ed["disruption_timer"]==0:
                    ed["orig_cap"]=ed["capacity"]; ed["disruption_timer"]=dur
                    ed["available"]=False; ed["carbon_multiplier"]=config.DISRUPTION_CARBON_MULTIPLIER
                    ed["capacity"]=max(1,int(ed["capacity"]*(1-config.DISRUPTION_CAPACITY_REDUCTION)))
                    ed["disruption_type"]="fleet_breakdown"
                    self.metrics.record_disruption_start((u,v,k))
                    self.disruption_log.append(dict(step=self._step_count,edge=f"{u}->{v}",
                        mode=mode,event="DISRUPTED",disruption_type="fleet_breakdown",duration=dur))

    def _disrupt_demand_spike(self, dur):
        retailers=[n for n,d in self._graph.nodes(data=True)
                   if d["role"]=="retailer" and d.get("demand_multiplier",1.0)==1.0]
        if not retailers: return
        node=str(self.rng.choice(retailers))
        mult=float(self.rng.uniform(config.DEMAND_SPIKE_MULTIPLIER_MIN,config.DEMAND_SPIKE_MULTIPLIER_MAX))
        nd=self._graph.nodes[node]; nd["demand_multiplier"]=mult; nd["demand_spike_timer"]=dur
        self.disruption_log.append(dict(step=self._step_count,edge=f"{node}",mode="demand",
            event="DISRUPTED",disruption_type="demand_spike",multiplier=round(mult,2),duration=dur))

    def _disrupt_port_congestion(self, dur):
        cands=[(u,v,k,d) for u,v,k,d in self._graph.edges(keys=True,data=True)
               if d["available"] and d["disruption_timer"]==0]
        if not cands: return
        u,v,k,data=cands[self.rng.integers(len(cands))]
        data["orig_cap"]=data["capacity"]; data["disruption_timer"]=dur
        data["capacity"]=max(1,int(data["capacity"]*config.PORT_CONGESTION_CAPACITY_FACTOR))
        data["carbon_multiplier"]=config.PORT_CONGESTION_CARBON_MULTIPLIER
        data["disruption_type"]="port_congestion"
        self.metrics.record_disruption_start((u,v,k))
        self.disruption_log.append(dict(step=self._step_count,edge=f"{u}->{v}",
            mode=data["mode"],event="DISRUPTED",disruption_type="port_congestion",duration=dur))

    # Demand

    def _generate_demands(self) -> Dict[str, float]:
        demands = {}
        for n, d in self._graph.nodes(data=True):
            if d["role"] == "retailer":
                base = max(0.0, float(self.rng.integers(
                    config.BASE_DEMAND_MIN, config.BASE_DEMAND_MAX))
                    + self.rng.normal(0, config.DEMAND_NOISE_STD))
                demands[n] = base * d.get("demand_multiplier", 1.0)
        return demands

    # Action execution — with ISO 14083 deposit

    def _execute_actions(self, actions, demands):
        total_cost = total_em = 0.0
        tier_cost  = {aid: 0.0 for aid in self.agent_ids}
        tier_em    = {aid: 0.0 for aid in self.agent_ids}
        raw_shipments = []

        for aid in self.agent_ids:
            chosen_mode = config.MODE_LIST[actions[aid] % config.N_MODES]
            pairs       = self._tier_pairs.get(aid, [])
            mode_edges  = self._tier_mode_edges.get(aid, {})
            for (u, v) in pairs:
                k = self._pick_edge(mode_edges.get((u, v), {}), chosen_mode)
                if k is None: continue
                data    = self._graph[u][v][k]
                src_inv = self._graph.nodes[u]["inventory"]
                qty     = min(src_inv, data["capacity"])
                if qty <= 0: continue
                em   = qty * data["distance"] * data["emission_factor"] * data["carbon_multiplier"]
                cost = qty * data["cost_per_unit"]
                self._graph.nodes[u]["inventory"] = max(0.0, src_inv - qty)
                dv = self._graph.nodes[v]["inventory"]
                self._graph.nodes[v]["inventory"] = min(config.MAX_INVENTORY, dv + qty)
                total_cost += cost; total_em += em
                tier_cost[aid] += cost; tier_em[aid] += em
                raw_shipments.append((u, v, data["mode"], qty, data["carbon_multiplier"], data["distance"]))

        for n, d in self._graph.nodes(data=True):
            total_cost += d["inventory"] * config.HOLDING_COST_PER_UNIT

        demand_met = demand_total = 0.0
        for r, dem in demands.items():
            demand_total += dem
            r_inv = self._graph.nodes[r]["inventory"]
            fulfilled = min(r_inv, dem)
            demand_met += fulfilled
            self._graph.nodes[r]["inventory"] = max(0.0, r_inv - fulfilled)

        unmet   = max(0.0, demand_total - demand_met)
        n_tiers = max(1, len(self.agent_ids))
        local_r = {
            aid: -(tier_cost[aid] + self.carbon_weight * tier_em[aid]
                   + config.SERVICE_PENALTY_WEIGHT * unmet / n_tiers)
            for aid in self.agent_ids
        }
        step_dep = _calc.step_deposit(raw_shipments, step=self._step_count)
        return total_cost, total_em, demand_met, demand_total, local_r, step_dep

    def _pick_edge(self, mode_dict, preferred):
        if preferred in mode_dict:
            k = mode_dict[preferred]
            if self._edge_available(k): return k
        for mode, k in mode_dict.items():
            if self._edge_available(k): return k
        return None

    def _edge_available(self, edge_key):
        for u, v, k, d in self._graph.edges(keys=True, data=True):
            if k == edge_key: return bool(d["available"])
        return False

    # Observations — includes GNN tensors

    def _all_obs(self) -> Dict[str, AgentObs]:
        node_feats, edge_adj, node_names = self._build_graph_tensors()
        obs = {aid: self._obs(aid) for aid in self.agent_ids}
        for aid in obs:
            obs[aid]["_node_feats"]  = node_feats
            obs[aid]["_edge_adj"]    = edge_adj
            obs[aid]["_node_names"]  = node_names
        return obs

    def _build_graph_tensors(self):
        role_order = {"supplier": 0, "dc": 1, "retailer": 2}
        all_nodes  = sorted(self._graph.nodes(data=True),
                            key=lambda nd: (role_order.get(nd[1]["role"], 3), nd[0]))
        node_names = [n for n, _ in all_nodes]
        N          = len(node_names)
        idx        = {n: i for i, n in enumerate(node_names)}

        node_feats = np.zeros((N, 5), dtype=np.float32)
        for i, (n, d) in enumerate(all_nodes):
            node_feats[i, 0] = d["inventory"] / config.MAX_INVENTORY
            node_feats[i, 1] = float(d["role"] == "supplier")
            node_feats[i, 2] = float(d["role"] == "dc")
            node_feats[i, 3] = float(d["role"] == "retailer")
            out_edges = list(self._graph.out_edges(n, data=True))
            if out_edges:
                dis = sum(1 for _, _, ed in out_edges if not ed["available"])
                node_feats[i, 4] = dis / len(out_edges)

        max_cost = max((d["cost_per_unit"] for _,_,_,d in self._graph.edges(keys=True,data=True)), default=1.0)
        max_cap  = max((d["capacity"]      for _,_,_,d in self._graph.edges(keys=True,data=True)), default=1.0)
        pair_data: Dict[tuple, list] = defaultdict(list)
        for u, v, _, d in self._graph.edges(keys=True, data=True):
            if u in idx and v in idx:
                pair_data[(idx[u], idx[v])].append(d)

        edge_adj = np.zeros((N, N, 5), dtype=np.float32)
        for (i, j), edges in pair_data.items():
            edge_adj[i,j,0]=float(np.mean([e["cost_per_unit"]/max_cost for e in edges]))
            edge_adj[i,j,1]=float(np.mean([e["emission_factor"]        for e in edges]))
            edge_adj[i,j,2]=float(np.mean([float(e["available"])       for e in edges]))
            edge_adj[i,j,3]=float(np.mean([e["carbon_multiplier"]/config.DISRUPTION_CARBON_MULTIPLIER for e in edges]))
            edge_adj[i,j,4]=float(np.mean([e["capacity"]/max_cap       for e in edges]))
        return node_feats, edge_adj, node_names

    def _obs(self, aid):
        pairs = self._tier_pairs.get(aid, [])
        if not pairs: return {}
        src_nodes = list({u for u,v in pairs})
        dst_nodes = list({v for u,v in pairs})
        avg_src   = float(np.mean([self._graph.nodes[n]["inventory"] for n in src_nodes]))
        avg_dst   = float(np.mean([self._graph.nodes[n]["inventory"] for n in dst_nodes]))
        n_total   = max(1, len({(u,v) for u,v,k in self.agent_edge_groups.get(aid, [])}))
        mode_edges= self._tier_mode_edges.get(aid, {})
        n_disrupted = sum(1 for (u,v) in pairs
                          if all(not self._graph[u][v][k]["available"]
                                 for k in mode_edges.get((u,v), {}).values()))
        worst_cm = max((self._graph[u][v][k]["carbon_multiplier"]
                        for (u,v) in pairs for k in mode_edges.get((u,v), {}).values()), default=1.0)
        shortfall = float(np.mean([max(0., config.MAX_INVENTORY*0.4 - self._graph.nodes[n]["inventory"])
                                   for n in dst_nodes]))
        step_phase = min(2, int(self._step_count / (config.EPISODE_LENGTH / 3)))
        tier_id    = 0 if "S_D" in aid else 1
        frac_down  = n_disrupted / n_total
        return {
            "src_inv_bin": self._disc(avg_src), "dst_inv_bin": self._disc(avg_dst),
            "frac_disrupted": frac_down,
            "frac_disrupted_bin": min(2, int(frac_down*3+0.5)),
            "worst_carbon_bin":   self._disc_carbon(worst_cm),
            "dst_shortfall_bin":  min(4, int(shortfall/(config.MAX_INVENTORY*0.1))),
            "step_phase": step_phase, "tier_id": tier_id,
            "_avg_src": avg_src, "_avg_dst": avg_dst,
            "_worst_cm": worst_cm, "_shortfall": shortfall,
            "_n_disrupted": n_disrupted, "_n_total": n_total,
            "_road_ok": self._mode_available(aid,"road"),
            "_rail_ok": self._mode_available(aid,"rail"),
            "_air_ok":  self._mode_available(aid,"air"),
        }

    def _mode_available(self, aid, mode):
        for (u,v), modes in self._tier_mode_edges.get(aid,{}).items():
            if mode in modes:
                k = modes[mode]
                if self._graph[u][v][k]["available"]: return True
        return False

    @staticmethod
    def observation_to_state_key(obs):
        return (obs.get("src_inv_bin",0), obs.get("dst_inv_bin",0),
                obs.get("frac_disrupted_bin",0), obs.get("worst_carbon_bin",0),
                obs.get("dst_shortfall_bin",0), obs.get("step_phase",0), obs.get("tier_id",0))

    @staticmethod
    def obs_to_vector(obs):
        nt = max(1, obs.get("_n_total",1))
        return [obs.get("_avg_src",0)/config.MAX_INVENTORY,
                obs.get("_avg_dst",0)/config.MAX_INVENTORY,
                obs.get("_n_disrupted",0)/nt,
                obs.get("_worst_cm",1.0)/config.DISRUPTION_CARBON_MULTIPLIER,
                obs.get("_shortfall",0)/config.MAX_INVENTORY,
                obs.get("step_phase",0)/2.0, obs.get("tier_id",0),
                float(obs.get("_road_ok",True)),
                float(obs.get("_rail_ok",True)),
                float(obs.get("_air_ok",True))]

    @staticmethod
    def _disc(val):
        step = config.MAX_INVENTORY / config.INV_BINS
        return min(int(val/step), config.INV_BINS-1)

    @staticmethod
    def _disc_carbon(cm):
        if cm <= 1.0: return 0
        if cm <= 1.6: return 1
        return 2

    def get_graph_snapshot(self): return self._graph
    def get_node_roles(self): return nx.get_node_attributes(self._graph, "role")

    @property
    def num_agents(self): return len(self.agent_ids)
