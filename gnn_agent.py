"""
gnn_agent.py — Graph Attention Network (GAT) + MAPPO agent.

Architecture:
  SupplyChainGAT
    2-layer edge-conditioned GAT (pure PyTorch, no external GNN library).
    Input  : node_feats [N,5], edge_adj [N,N,5]
    Output : node embeddings [N, GNN_OUT_DIM=64]

  GNNPPOAgent
    - Actor (decentralised): pools tier-relevant node embeddings -> 128-dim
                              local state -> policy logits.
    - Critic (centralised):  mean-pools ALL node embeddings -> 64-dim
                              global state -> scalar value.
    This is the CTDE (Centralized Training / Decentralized Execution)
    scheme described in MAPPO.

Node feature dims (NODE_DIM = 5):
  [inv_norm, is_supplier, is_dc, is_retailer, disruption_frac]

Edge feature dims (EDGE_DIM = 5):
  [cost_norm, emission_factor, available, carbon_mult_norm, capacity_norm]
"""

import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import config

DEVICE = torch.device(config.DEVICE)

# -------------------------------------------------------------
# Constants
# -------------------------------------------------------------
NODE_DIM    = 5
EDGE_DIM    = 5
GNN_HIDDEN  = 32
GNN_OUT     = 64      # per-node embedding dimension
ACTOR_IN    = 128     # cat(src_pool[64], dst_pool[64])
CRITIC_IN   = 64      # mean pool over ALL nodes


# -------------------------------------------------------------
# 2-layer edge-conditioned GAT
# -------------------------------------------------------------

class SupplyChainGAT(nn.Module):
    """
    Dense edge-conditioned Graph Attention Network.
    Works on small graphs (N ≤ ~50) without sparse indexing.

    Layer formula:
        alpha_ij = LeakyReLU( W_att · [Wh_i || Wh_j || We_ij] )
        h_i'     = ELU( LayerNorm( Σ_j softmax_j(alpha) · Wh_j ) )

    Edge features are re-projected at each layer directly from the
    raw EDGE_DIM input, so no information is lost through layers.
    """

    def __init__(self, node_in: int = NODE_DIM, edge_in: int = EDGE_DIM,
                 hidden: int = GNN_HIDDEN, out: int = GNN_OUT):
        super().__init__()
        # Layer 1
        self.W1     = nn.Linear(node_in,  hidden, bias=False)
        self.E1     = nn.Linear(edge_in,  hidden, bias=False)
        self.att1   = nn.Linear(3 * hidden, 1)
        self.norm1  = nn.LayerNorm(hidden)

        # Layer 2
        self.W2     = nn.Linear(hidden,   out,    bias=False)
        self.E2     = nn.Linear(edge_in,  out,    bias=False)
        self.att2   = nn.Linear(3 * out,  1)
        self.norm2  = nn.LayerNorm(out)

    def forward(
        self,
        node_feats:     torch.Tensor,        # [N, NODE_DIM]
        edge_adj:       torch.Tensor,        # [N, N, EDGE_DIM]
        return_attn:    bool = False
    ):
        """
        Returns [N, GNN_OUT] node embeddings.
        If return_attn=True, also returns attention weight tensor [N, N] from layer 2.
        """
        h, _     = self._gat_layer_attn(node_feats, edge_adj,
                                         self.W1, self.E1, self.att1, self.norm1)
        h, alpha = self._gat_layer_attn(h,          edge_adj,
                                         self.W2, self.E2, self.att2, self.norm2)
        if return_attn:
            return h, alpha
        return h

    def _gat_layer_attn(
        self,
        h:        torch.Tensor,
        edge_raw: torch.Tensor,
        W: nn.Linear, E: nn.Linear, att: nn.Linear, norm: nn.LayerNorm
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same as _gat_layer but also returns attention weights."""
        N   = h.size(0)
        Wh  = W(h)
        We  = E(edge_raw)
        hi  = Wh.unsqueeze(1).expand(-1, N, -1)
        hj  = Wh.unsqueeze(0).expand(N, -1, -1)
        alpha = F.leaky_relu(
            att(torch.cat([hi, hj, We], dim=-1)),
            negative_slope=0.2
        ).squeeze(-1)
        mask  = (edge_raw.abs().sum(-1) > 1e-6)
        alpha = alpha.masked_fill(~mask, -1e9)
        alpha = torch.softmax(alpha, dim=1).nan_to_num(0.0)
        out   = (alpha.unsqueeze(-1) * hj).sum(dim=1)
        return norm(F.elu(out)), alpha


# -------------------------------------------------------------
# Alternative encoders: GCN and GraphSAGE
# Same interface as SupplyChainGAT: [N,NODE_DIM], [N,N,EDGE_DIM] -> [N, GNN_OUT]
# -------------------------------------------------------------

class SupplyChainGCN(nn.Module):
    """
    2-layer Graph Convolutional Network (no attention, no edge features).
    h_i' = ELU( LayerNorm( W · mean_{j ∈ N(i)} h_j ) )
    """

    def __init__(self, node_in: int = NODE_DIM, edge_in: int = EDGE_DIM,
                 hidden: int = GNN_HIDDEN, out: int = GNN_OUT):
        super().__init__()
        self.W1    = nn.Linear(node_in, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.W2    = nn.Linear(hidden,  out)
        self.norm2 = nn.LayerNorm(out)

    def _gcn_layer(self, h: torch.Tensor, edge_adj: torch.Tensor,
                   W: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        mask  = (edge_adj.abs().sum(-1) > 1e-6).float()  # [N, N]
        deg   = mask.sum(dim=1, keepdim=True).clamp(min=1)
        # mean of neighbour features (mask out absent edges)
        agg   = (mask.unsqueeze(-1) * h.unsqueeze(0)).sum(dim=1) / deg  # [N, d_in]
        return norm(F.elu(W(agg)))

    def forward(self, node_feats: torch.Tensor,
                edge_adj: torch.Tensor) -> torch.Tensor:
        h = self._gcn_layer(node_feats, edge_adj, self.W1, self.norm1)
        h = self._gcn_layer(h,          edge_adj, self.W2, self.norm2)
        return h


class SupplyChainGraphSAGE(nn.Module):
    """
    2-layer GraphSAGE: h_i' = ELU( LayerNorm( W · concat(h_i, mean_j(h_j)) ) )
    Edge availability used as binary gate on neighbour aggregation.
    """

    def __init__(self, node_in: int = NODE_DIM, edge_in: int = EDGE_DIM,
                 hidden: int = GNN_HIDDEN, out: int = GNN_OUT):
        super().__init__()
        self.W1    = nn.Linear(node_in * 2, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.W2    = nn.Linear(hidden * 2,  out)
        self.norm2 = nn.LayerNorm(out)

    def _sage_layer(self, h: torch.Tensor, edge_adj: torch.Tensor,
                    W: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        # Use edge availability (index 2 in edge features) as gate
        avail = edge_adj[..., 2]                          # [N, N]  0 or (0,1]
        mask  = (edge_adj.abs().sum(-1) > 1e-6).float()  # [N, N]
        gate  = avail * mask                              # [N, N]
        deg   = gate.sum(dim=1, keepdim=True).clamp(min=1)
        agg   = (gate.unsqueeze(-1) * h.unsqueeze(0)).sum(dim=1) / deg  # [N, d_in]
        cat   = torch.cat([h, agg], dim=-1)               # [N, 2*d_in]
        return norm(F.elu(W(cat)))

    def forward(self, node_feats: torch.Tensor,
                edge_adj: torch.Tensor) -> torch.Tensor:
        h = self._sage_layer(node_feats, edge_adj, self.W1, self.norm1)
        h = self._sage_layer(h,          edge_adj, self.W2, self.norm2)
        return h


_ENCODER_REGISTRY = {
    "gat":  SupplyChainGAT,
    "gcn":  SupplyChainGCN,
    "sage": SupplyChainGraphSAGE,
}


# -------------------------------------------------------------
# Actor-Critic heads
# -------------------------------------------------------------

class _GNNActorCritic(nn.Module):
    def __init__(self, n_actions: int, encoder_type: str = "gat"):
        super().__init__()
        enc_cls  = _ENCODER_REGISTRY.get(encoder_type, SupplyChainGAT)
        self.gnn = enc_cls()
        self.encoder_type = encoder_type

        # Decentralised actor: 128 -> 64 -> n_actions
        self.actor = nn.Sequential(
            nn.Linear(ACTOR_IN, 64), nn.Tanh(),
            nn.Linear(64, n_actions)
        )
        # Centralised critic: 64 -> 64 -> 1
        self.critic = nn.Sequential(
            nn.Linear(CRITIC_IN, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def embed(
        self,
        node_feats: torch.Tensor,  # [N, 5]
        edge_adj:   torch.Tensor   # [N, N, 5]
    ) -> torch.Tensor:             # [N, 64]
        result = self.gnn(node_feats, edge_adj)
        # GAT returns (embeddings, attn) when return_attn=True, but default is just embeddings
        if isinstance(result, tuple):
            return result[0]
        return result

    def actor_state(
        self,
        h:          torch.Tensor,  # [N, 64]
        src_idx:    List[int],
        dst_idx:    List[int]
    ) -> torch.Tensor:             # [128]
        h_src = h[src_idx].mean(dim=0)  # [64]
        h_dst = h[dst_idx].mean(dim=0)  # [64]
        return torch.cat([h_src, h_dst])  # [128]

    def critic_state(
        self,
        h: torch.Tensor            # [N, 64]
    ) -> torch.Tensor:             # [64]
        return h.mean(dim=0)

    def act(
        self,
        node_feats: torch.Tensor,
        edge_adj:   torch.Tensor,
        src_idx:    List[int],
        dst_idx:    List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h       = self.embed(node_feats, edge_adj)
        a_state = self.actor_state(h, src_idx, dst_idx)
        c_state = self.critic_state(h)

        dist = Categorical(logits=self.actor(a_state))
        act  = dist.sample()
        return act, dist.log_prob(act), dist.entropy(), self.critic(c_state).squeeze()


# -------------------------------------------------------------
# GNN-PPO Agent (CTDE MAPPO)
# -------------------------------------------------------------

# Tier -> (src_role, dst_role) lookup
TIER_ROLES = {
    "tier_S_D": ("supplier", "dc"),
    "tier_D_R": ("dc",       "retailer"),
}


class GNNPPOAgent:
    """
    MAPPO agent whose policy is conditioned on GNN-encoded graph state.

    Usage matches PPOAgent interface:
        agent.select_action(obs)        — returns int
        agent.store_transition(r, done) — buffers transition
        agent.update_from_buffer()      — PPO update
        agent.buffer_full()             — bool
    """

    def __init__(self, agent_id: str, n_actions: int = config.N_MODES,
                 lr: float = config.PPO_LR, encoder_type: str = "gat"):
        self.agent_id     = agent_id
        self.n_actions    = n_actions
        self.encoder_type = encoder_type

        src_role, dst_role = TIER_ROLES.get(agent_id, ("supplier", "dc"))
        self.src_role = src_role
        self.dst_role = dst_role

        self.net = _GNNActorCritic(n_actions, encoder_type=encoder_type).to(DEVICE)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._reset_buffer()

    # -- Utilities --------------------------------------------------

    @staticmethod
    def _to_tensors(obs: Dict[str, Any]):
        """Extract GNN tensors from obs dict and move to DEVICE."""
        nf = torch.tensor(obs["_node_feats"], dtype=torch.float32).to(DEVICE)
        ea = torch.tensor(obs["_edge_adj"],   dtype=torch.float32).to(DEVICE)
        return nf, ea

    def _role_indices(self, node_names: List[str], role: str) -> List[int]:
        # node_names already sorted supplier->dc->retailer by environment
        from environment import SupplyChainEnv
        env_dummy_graph = None
        # We build role->idx from the name prefix convention: S*, D*, R*
        prefix = {"supplier": "S", "dc": "D", "retailer": "R"}.get(role, "S")
        return [i for i, n in enumerate(node_names) if n.startswith(prefix)]

    # -- Action selection -------------------------------------------

    def select_action(self, obs: Dict[str, Any]) -> int:
        nf, ea = self._to_tensors(obs)
        nn_names = obs["_node_names"]
        src_idx  = self._role_indices(nn_names, self.src_role)
        dst_idx  = self._role_indices(nn_names, self.dst_role)

        with torch.no_grad():
            act, lp, _, v = self.net.act(nf, ea, src_idx, dst_idx)

        self._last = dict(nf=nf, ea=ea, src_idx=src_idx, dst_idx=dst_idx,
                          act=int(act), lp=float(lp), v=float(v))
        return int(act)

    # -- Buffer -----------------------------------------------------

    def _reset_buffer(self):
        self._buf: Dict[str, list] = defaultdict(list)

    def store_transition(self, reward: float, done: bool):
        if not hasattr(self, "_last"):
            return
        L = self._last
        self._buf["nf"].append(L["nf"])
        self._buf["ea"].append(L["ea"])
        self._buf["src_idx"].append(L["src_idx"])
        self._buf["dst_idx"].append(L["dst_idx"])
        self._buf["acts"].append(L["act"])
        self._buf["lps"].append(L["lp"])
        self._buf["vals"].append(L["v"])
        self._buf["rews"].append(reward)
        self._buf["dns"].append(done)

    def buffer_full(self) -> bool:
        return len(self._buf["rews"]) >= config.PPO_ROLLOUT_STEPS

    # -- PPO Update -------------------------------------------------

    def update_from_buffer(self):
        rews = self._buf["rews"]
        if len(rews) < 2:
            self._reset_buffer()
            return

        # Discounted returns
        G, rets = 0.0, []
        for r, d in zip(reversed(rews), reversed(self._buf["dns"])):
            G = r + config.PPO_GAMMA * G * (1 - int(d))
            rets.insert(0, G)
        ret_t  = torch.tensor(rets,                dtype=torch.float32).to(DEVICE)
        old_lp = torch.tensor(self._buf["lps"],   dtype=torch.float32).to(DEVICE)
        acts_t = torch.tensor(self._buf["acts"],  dtype=torch.long).to(DEVICE)

        T = len(rews)

        # Pre-compute all actor-states and critic-states in one batched GNN pass
        # This converts T sequential forward passes -> T individual (still sequential
        # but without the redundant entropy recomputation each epoch).
        nf_list  = self._buf["nf"]        # list of [N, 5] tensors
        ea_list  = self._buf["ea"]        # list of [N, N, 5] tensors
        s_idx_list = self._buf["src_idx"]
        d_idx_list = self._buf["dst_idx"]

        def _compute_actor_states():
            a_states, c_states = [], []
            for t in range(T):
                h = self.net.embed(nf_list[t], ea_list[t])
                a_states.append(self.net.actor_state(h, s_idx_list[t], d_idx_list[t]))
                c_states.append(self.net.critic_state(h))
            return torch.stack(a_states), torch.stack(c_states)

        # Compute once outside epoch loop (reused for advantage baseline)
        with torch.no_grad():
            a_st0, c_st0 = _compute_actor_states()
            base_vals = self.net.critic(c_st0).squeeze(-1)

        adv_t = ret_t - base_vals
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(config.PPO_EPOCHS):
            # Re-run GNN for gradient flow (cannot reuse cached states with grad)
            a_states, c_states = _compute_actor_states()
            dist = Categorical(logits=self.net.actor(a_states))   # [T, n_actions]
            nlp  = dist.log_prob(acts_t)                          # [T]
            ent  = dist.entropy().mean()
            val  = self.net.critic(c_states).squeeze(-1)          # [T]

            r    = torch.exp(nlp - old_lp)
            loss = (
                -torch.min(r * adv_t,
                           torch.clamp(r, 1 - config.PPO_CLIP_EPS,
                                       1 + config.PPO_CLIP_EPS) * adv_t).mean()
                + config.PPO_VALUE_COEF  * (ret_t - val).pow(2).mean()
                - config.PPO_ENTROPY_COEF * ent
            )
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.opt.step()

        self._reset_buffer()

    # -- Checkpoint -------------------------------------------------

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"model": self.net.state_dict(),
                    "opt":   self.opt.state_dict()}, path)

    def load(self, path: str):
        c = torch.load(path, map_location=DEVICE, weights_only=True)
        self.net.load_state_dict(c["model"])
        self.opt.load_state_dict(c["opt"])

    # Compatibility shim so evaluation loop works unchanged
    def select_action_greedy(self, obs: Dict[str, Any]) -> int:
        return self.select_action(obs)

    def end_episode(self):
        pass


# -------------------------------------------------------------
# Factory
# -------------------------------------------------------------

def build_gnn_agents(env, encoder_type: str = "gat") -> Dict[str, GNNPPOAgent]:
    return {aid: GNNPPOAgent(aid, n_actions=config.N_MODES,
                              encoder_type=encoder_type)
            for aid in env.agent_ids}
