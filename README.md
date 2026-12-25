# Carbon-aware supply chain optimization with multi-agent RL

Two cooperating agents choose road, rail or air for freight moving across a simulated 12-city Indian logistics network. One agent controls supplier to distribution centre flows, the other controls distribution centre to retailer flows. They trade off cost, carbon emissions and unmet demand while routes are randomly disrupted.

Final-year B.Tech project at VIT Chennai by Harishankar S, Sriyaa S and Muralidharan M, guided by Dr. Venkatraman S.

## What is inside

- **Network:** 3 suppliers, 4 distribution centres and 5 retailers, joined by 13 routes with real distances
- **Disruptions:** link closure, facility outage, fleet breakdown, demand spike and port congestion
- **Agents:** tabular Q-learning, PPO, DQN and a graph neural network variant (GNN-MAPPO)
- **Baselines:** cost-only, carbon-only and random
- **Carbon accounting:** ISO 14083 / GLEC emission factors for India
- **Dashboard:** Streamlit control tower with a live map, backed by a FastAPI server

## Run it

```bash
pip install -r requirements.txt

python main.py                   # evaluate, using the saved checkpoints
python main.py --force-retrain   # train again from scratch
python main.py --demo            # step-by-step disruption demo

python server.py                 # API on localhost:8000
streamlit run app.py             # dashboard
```

## Main files

| File | Purpose |
|---|---|
| `environment.py` | Supply chain simulation and disruptions |
| `agents.py`, `gnn_agent.py` | Learning agents and baselines |
| `training.py`, `evaluation.py` | Training loops and policy comparison |
| `carbon_calculator.py` | Emissions accounting |
| `config.py` | Every setting and hyperparameter |
| `app.py`, `server.py` | Dashboard and API |

The network, demand and disruptions are simulated, so results describe the model and not a real operator.
