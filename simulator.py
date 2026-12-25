"""
simulator.py — Thin wrapper used by server.py for a clean step interface.
Connects the environment + agent dict into a single .step() call.
"""

import config

class Simulator:
    """
    Wraps SupplyChainEnv + agents dict.
    Used by server.py to keep the main loop clean.
    """
    def __init__(self, env, agents: dict):
        self.env    = env
        self.agents = agents

    def step(self, actions: dict):
        """
        actions: {agent_id → mode_index}
        Returns: (obs, rewards, done, info)
        """
        return self.env.step(actions)

    def reset(self):
        return self.env.reset()
