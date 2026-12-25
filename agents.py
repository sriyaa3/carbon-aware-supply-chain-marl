"""
agents.py — All agent classes + factories + checkpoint helpers.

Action space = {0:road, 1:rail, 2:air}  (config.N_MODES = 3)
- CostOnlyAgent   -> always picks road (index 0) unless disrupted
- CarbonOnlyAgent -> always picks rail (index 1) unless disrupted
- RandomAgent     -> uniform random
- TabularQLearningAgent -> independent Q-learning
- PPOAgent        -> proximal policy optimisation (requires torch)
"""

import os, pickle, random
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np
import config

try:
    import torch, torch.nn as nn, torch.optim as optim
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# =======================================================
# Abstract base
# =======================================================

class BaseAgent(ABC):
    def __init__(self, agent_id: str, n_actions: int):
        self.agent_id  = agent_id
        self.n_actions = n_actions

    @abstractmethod
    def select_action(self, obs: Dict[str, Any]) -> int: ...
    def update(self, *a, **kw): pass
    def end_episode(self): pass
    def save(self, path: str): pass
    def load(self, path: str): pass


# =======================================================
# Tabular Q-Learning
# =======================================================

class TabularQLearningAgent(BaseAgent):
    """
    Independent Q-table per agent.
    State key = 7-tuple from observation_to_state_key().
    Action     = mode index (0/1/2).
    """

    def __init__(self, agent_id, n_actions=config.N_MODES,
                 lr=config.LEARNING_RATE, gamma=config.GAMMA,
                 epsilon=config.EPSILON_START,
                 epsilon_end=config.EPSILON_END,
                 epsilon_decay=config.EPSILON_DECAY):
        super().__init__(agent_id, n_actions)
        self.lr = lr; self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_end = epsilon_end; self.epsilon_decay = epsilon_decay
        self._q: Dict[tuple, np.ndarray] = {}

    def _row(self, key: tuple) -> np.ndarray:
        if key not in self._q:
            self._q[key] = np.zeros(self.n_actions)
        return self._q[key]

    @staticmethod
    def obs_to_key(obs: Dict[str, Any]) -> tuple:
        from environment import SupplyChainEnv
        return SupplyChainEnv.observation_to_state_key(obs)

    def select_action(self, obs):
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(np.argmax(self._row(self.obs_to_key(obs))))

    def select_action_greedy(self, obs):
        return int(np.argmax(self._row(self.obs_to_key(obs))))

    def update(self, state_key, action, reward, next_key, done):
        q = self._row(state_key)
        qn = 0.0 if done else float(np.max(self._row(next_key)))
        q[action] += self.lr * (reward + self.gamma * qn - q[action])

    def end_episode(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q": self._q, "eps": self.epsilon}, f)

    def load(self, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self._q = d["q"]; self.epsilon = d["eps"]


# =======================================================
# PPO (optional)
# =======================================================

if TORCH_AVAILABLE:
    class _AC(nn.Module):
        def __init__(self, obs_sz, n_act, hidden):
            super().__init__()
            self.trunk  = nn.Sequential(
                nn.Linear(obs_sz, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh())
            self.actor  = nn.Linear(hidden, n_act)
            self.critic = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.trunk(x)
            return self.actor(h), self.critic(h).squeeze(-1)

        def act(self, x):
            lg, v = self(x); d = Categorical(logits=lg); a = d.sample()
            return a, d.log_prob(a), d.entropy(), v

    class PPOAgent(BaseAgent):
        OBS_SIZE = 10
        def __init__(self, agent_id, n_actions=config.N_MODES,
                     obs_size=OBS_SIZE, hidden=config.PPO_HIDDEN_SIZE,
                     lr=config.PPO_LR):
            super().__init__(agent_id, n_actions)
            self.net = _AC(obs_size, n_actions, hidden)
            self.opt = optim.Adam(self.net.parameters(), lr=lr)
            self._reset()

        def _reset(self):
            self._obs=[]; self._acts=[]; self._lps=[]
            self._vals=[]; self._rews=[]; self._dns=[]

        def select_action(self, obs):
            from environment import SupplyChainEnv
            x = torch.tensor(SupplyChainEnv.obs_to_vector(obs),
                              dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a, lp, _, v = self.net.act(x)
            self._last = dict(obs=SupplyChainEnv.obs_to_vector(obs),
                              act=int(a), lp=float(lp), v=float(v))
            return int(a)

        def store_transition(self, reward, done):
            if not hasattr(self, "_last"): return
            L = self._last
            self._obs.append(L["obs"]); self._acts.append(L["act"])
            self._lps.append(L["lp"]);  self._vals.append(L["v"])
            self._rews.append(reward);  self._dns.append(done)

        def update_from_buffer(self):
            if len(self._rews) < 2: self._reset(); return
            G, rets = 0.0, []
            for r, d in zip(reversed(self._rews), reversed(self._dns)):
                G = r + config.PPO_GAMMA * G * (1-int(d)); rets.insert(0,G)
            obs  = torch.tensor(self._obs,  dtype=torch.float32)
            acts = torch.tensor(self._acts, dtype=torch.long)
            olp  = torch.tensor(self._lps,  dtype=torch.float32)
            ret  = torch.tensor(rets,        dtype=torch.float32)
            adv  = ret - torch.tensor(self._vals, dtype=torch.float32)
            adv  = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(config.PPO_EPOCHS):
                lg, val = self.net(obs); d2 = Categorical(logits=lg)
                nlp = d2.log_prob(acts); ent = d2.entropy().mean()
                r   = torch.exp(nlp - olp)
                loss = (-torch.min(r*adv, torch.clamp(r,1-config.PPO_CLIP_EPS,
                                   1+config.PPO_CLIP_EPS)*adv).mean()
                        + config.PPO_VALUE_COEF*(ret-val).pow(2).mean()
                        - config.PPO_ENTROPY_COEF*ent)
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
            self._reset()

        def buffer_full(self):
            return len(self._rews) >= config.PPO_ROLLOUT_STEPS

        def save(self, path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save({"model": self.net.state_dict(),
                        "opt":   self.opt.state_dict()}, path)

        def load(self, path):
            c = torch.load(path, map_location="cpu")
            self.net.load_state_dict(c["model"])
            self.opt.load_state_dict(c["opt"])
else:
    class PPOAgent(BaseAgent):   # type: ignore
        def __init__(self, *a, **kw): raise ImportError("PPO requires PyTorch")
        def select_action(self, o):   raise ImportError("PyTorch not available")


# =======================================================
# DQN — single-agent baseline (requires torch)
# =======================================================

if TORCH_AVAILABLE:
    from collections import deque

    class _ReplayBuffer:
        """Circular experience replay buffer."""
        def __init__(self, capacity=10_000):
            self._buf = deque(maxlen=capacity)

        def push(self, s, a, r, ns, done):
            self._buf.append((s, a, r, ns, done))

        def sample(self, batch_size):
            idx  = np.random.choice(len(self._buf), batch_size, replace=False)
            batch = [self._buf[i] for i in idx]
            s, a, r, ns, d = zip(*batch)
            return (np.array(s,  dtype=np.float32),
                    np.array(a,  dtype=np.int64),
                    np.array(r,  dtype=np.float32),
                    np.array(ns, dtype=np.float32),
                    np.array(d,  dtype=np.float32))

        def __len__(self): return len(self._buf)

    class _DQNNetwork(nn.Module):
        def __init__(self, obs_dim, n_act, hidden=64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden),  nn.ReLU(),
                nn.Linear(hidden, n_act)
            )
        def forward(self, x): return self.net(x)

    class DQNAgent(BaseAgent):
        """
        Single-agent DQN baseline.
        Uses the same 10-dim flat observation vector as PPOAgent.
        For multi-agent environments, each DQN instance acts independently
        (one DQNAgent per tier, same interface as PPOAgent).
        """
        OBS_SIZE = 10

        def __init__(self, agent_id, n_actions=config.N_MODES,
                     obs_size=OBS_SIZE, hidden=64,
                     lr=1e-3, gamma=config.PPO_GAMMA,
                     epsilon_start=config.EPSILON_START,
                     epsilon_end=config.EPSILON_END,
                     epsilon_decay=config.EPSILON_DECAY,
                     buffer_capacity=10_000, batch_size=64,
                     target_update_freq=100, warmup=500):
            super().__init__(agent_id, n_actions)
            self.gamma         = gamma
            self.epsilon       = epsilon_start
            self.epsilon_end   = epsilon_end
            self.epsilon_decay = epsilon_decay
            self.batch_size    = batch_size
            self.target_update_freq = target_update_freq
            self.warmup        = warmup
            self._step         = 0

            self.online = _DQNNetwork(obs_size, n_actions, hidden)
            self.target = _DQNNetwork(obs_size, n_actions, hidden)
            self.target.load_state_dict(self.online.state_dict())
            self.target.eval()
            self.opt    = torch.optim.Adam(self.online.parameters(), lr=lr)
            self.buffer = _ReplayBuffer(buffer_capacity)
            self._last_obs = None
            self._last_act = None

        def _obs_vec(self, obs):
            from environment import SupplyChainEnv
            return np.array(SupplyChainEnv.obs_to_vector(obs), dtype=np.float32)

        def select_action(self, obs) -> int:
            self._last_obs = self._obs_vec(obs)
            if random.random() < self.epsilon:
                a = random.randrange(self.n_actions)
            else:
                with torch.no_grad():
                    q = self.online(torch.tensor(self._last_obs).unsqueeze(0))
                a = int(q.argmax(dim=1).item())
            self._last_act = a
            return a

        def select_action_greedy(self, obs) -> int:
            v = self._obs_vec(obs)
            with torch.no_grad():
                q = self.online(torch.tensor(v).unsqueeze(0))
            return int(q.argmax(dim=1).item())

        def store_transition(self, reward, done):
            if self._last_obs is None:
                return
            # We store a dummy next_obs identical to last for now;
            # actual next_obs is set in update()
            self._pending = (self._last_obs, self._last_act, reward, done)

        def update(self, next_obs_raw, reward, done):
            """Full DQN update: push to buffer, sample, train."""
            if self._last_obs is None:
                return
            ns = self._obs_vec(next_obs_raw)
            self.buffer.push(self._last_obs, self._last_act, reward, ns, done)
            self._step += 1

            # Epsilon decay
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

            if len(self.buffer) < self.warmup:
                return

            s, a, r, ns_, d = self.buffer.sample(self.batch_size)
            s_t   = torch.tensor(s)
            a_t   = torch.tensor(a)
            r_t   = torch.tensor(r)
            ns_t  = torch.tensor(ns_)
            d_t   = torch.tensor(d)

            q_curr = self.online(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                q_next = self.target(ns_t).max(1).values
            q_tgt  = r_t + self.gamma * q_next * (1 - d_t)

            loss = nn.functional.mse_loss(q_curr, q_tgt)
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
            self.opt.step()

            if self._step % self.target_update_freq == 0:
                self.target.load_state_dict(self.online.state_dict())

        def end_episode(self):
            pass

        def save(self, path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save({"online": self.online.state_dict(),
                        "opt":    self.opt.state_dict(),
                        "eps":    self.epsilon}, path)

        def load(self, path):
            c = torch.load(path, map_location="cpu", weights_only=True)
            self.online.load_state_dict(c["online"])
            self.target.load_state_dict(c["online"])
            self.opt.load_state_dict(c["opt"])
            self.epsilon = c.get("eps", self.epsilon_end)

else:
    class DQNAgent(BaseAgent):  # type: ignore
        def __init__(self, *a, **kw): raise ImportError("DQN requires PyTorch")
        def select_action(self, o):   raise ImportError("PyTorch not available")


# =======================================================
# Baselines  — mode-index based
# =======================================================

class CostOnlyAgent(BaseAgent):
    """
    Always picks road (cheapest).
    Falls back to rail then air if road is fully disrupted in the tier.
    """
    def select_action(self, obs):
        if obs.get("_road_ok", True): return 0   # road
        if obs.get("_rail_ok", True): return 1   # rail fallback
        return 2                                  # air last resort

class CarbonOnlyAgent(BaseAgent):
    """
    Always picks rail (cleanest, 5x less emissions than road).
    Falls back to road then air.
    This policy costs ~2x more than CostOnly -> visible trade-off.
    """
    def select_action(self, obs):
        if obs.get("_rail_ok", True): return 1   # rail
        if obs.get("_road_ok", True): return 0   # road fallback
        return 2                                  # air last resort

class RandomAgent(BaseAgent):
    def select_action(self, obs):
        return random.randrange(self.n_actions)


# =======================================================
# Factories
# =======================================================

def build_rl_agents(env) -> Dict[str, TabularQLearningAgent]:
    return {aid: TabularQLearningAgent(aid) for aid in env.agent_ids}

def build_ppo_agents(env) -> Dict[str, PPOAgent]:
    return {aid: PPOAgent(aid, obs_size=env.OBS_SIZE) for aid in env.agent_ids}

def build_dqn_agents(env) -> Dict[str, "DQNAgent"]:
    return {aid: DQNAgent(aid, obs_size=env.OBS_SIZE) for aid in env.agent_ids}

def build_baseline_agents(env, policy: str) -> Dict[str, BaseAgent]:
    cls = {"cost": CostOnlyAgent, "carbon": CarbonOnlyAgent,
           "random": RandomAgent}.get(policy)
    if cls is None: raise ValueError(f"Unknown policy: {policy}")
    return {aid: cls(aid, config.N_MODES) for aid in env.agent_ids}

# =======================================================
# Checkpoint helpers
# =======================================================

def save_all_agents(agents, tag="ql"):
    for aid, a in agents.items():
        a.save(os.path.join(config.CHECKPOINT_DIR, tag, f"{aid}.pkl"))
    print(f"  Saved {len(agents)} agents -> {config.CHECKPOINT_DIR}/{tag}/")

def load_all_agents(agents, tag="ql") -> bool:
    for aid, a in agents.items():
        p = os.path.join(config.CHECKPOINT_DIR, tag, f"{aid}.pkl")
        if not os.path.exists(p): return False
        try: a.load(p)
        except Exception: return False
    print(f"  Loaded {len(agents)} agents <- {config.CHECKPOINT_DIR}/{tag}/")
    return True


# ── patch_baseline_obs re-exported from utils for backward compat ──
def patch_baseline_obs(env, obs: dict) -> dict:
    from utils import patch_baseline_obs as _p
    return _p(env, obs)
