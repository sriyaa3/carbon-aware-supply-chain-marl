"""
training.py — QL, PPO, and DQN training loops.
"""

from typing import Dict, List, Tuple
import numpy as np
import config
from agents import TabularQLearningAgent, TORCH_AVAILABLE


def train_ql_agents(env, agents, num_episodes=config.NUM_TRAIN_EPISODES,
                    verbose=True) -> Tuple[Dict, List[float]]:
    log = []
    for ep in range(1, num_episodes + 1):
        obs   = env.reset()
        keys  = {aid: TabularQLearningAgent.obs_to_key(o) for aid, o in obs.items()}
        ep_r  = 0.0; done = False

        while not done:
            acts = {aid: agents[aid].select_action(obs[aid]) for aid in env.agent_ids}
            nobs, rewards, done, info = env.step(acts)
            nkeys = {aid: TabularQLearningAgent.obs_to_key(nobs[aid]) for aid in env.agent_ids}

            for aid in env.agent_ids:
                agents[aid].update(keys[aid], acts[aid],
                                   rewards[aid] / config.REWARD_SCALE,
                                   nkeys[aid], done)
            keys = nkeys; obs = nobs
            ep_r += info["r_global"]

        for a in agents.values(): a.end_episode()
        log.append(ep_r)

        if verbose and ep % 200 == 0:
            avg = np.mean(log[-200:])
            eps = agents[env.agent_ids[0]].epsilon
            print(f"  [QL] Ep {ep:5d}/{num_episodes}  AvgR={avg:10.0f}  eps={eps:.3f}")

    return agents, log


def train_ppo_agents(env, agents, num_episodes=config.NUM_TRAIN_EPISODES,
                     verbose=True) -> Tuple[Dict, List[float]]:
    if not TORCH_AVAILABLE:
        raise ImportError("PPO requires PyTorch")
    log = []
    for ep in range(1, num_episodes + 1):
        obs = env.reset(); ep_r = 0.0; done = False
        while not done:
            acts = {aid: agents[aid].select_action(obs[aid]) for aid in env.agent_ids}
            nobs, rewards, done, info = env.step(acts)
            for aid in env.agent_ids:
                agents[aid].store_transition(rewards[aid] / config.REWARD_SCALE, done)
                if agents[aid].buffer_full(): agents[aid].update_from_buffer()
            obs = nobs; ep_r += info["r_global"]
        for aid in env.agent_ids: agents[aid].update_from_buffer()
        log.append(ep_r)
        if verbose and ep % 200 == 0:
            print(f"  [PPO] Ep {ep:5d}/{num_episodes}  AvgR={np.mean(log[-200:]):10.0f}")
    return agents, log


def train_dqn_agents(env, agents, num_episodes=config.NUM_TRAIN_EPISODES,
                     verbose=True) -> Tuple[Dict, List[float]]:
    """
    DQN training: independent DQN per tier-agent.
    Unlike PPO, DQN uses an update() call that takes the next observation.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("DQN requires PyTorch")
    log = []
    for ep in range(1, num_episodes + 1):
        obs = env.reset(); ep_r = 0.0; done = False
        while not done:
            acts = {aid: agents[aid].select_action(obs[aid]) for aid in env.agent_ids}
            nobs, rewards, done, info = env.step(acts)
            for aid in env.agent_ids:
                agents[aid].update(nobs[aid], rewards[aid] / config.REWARD_SCALE, done)
            obs = nobs; ep_r += info["r_global"]
        log.append(ep_r)
        if verbose and ep % 200 == 0:
            print(f"  [DQN] Ep {ep:5d}/{num_episodes}  AvgR={np.mean(log[-200:]):10.0f}")
    return agents, log
