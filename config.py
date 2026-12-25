"""
config.py — Single source of truth for all hyperparameters.
Merged: pjt-2 final (geo data + GNN) + claude based project (5 disruption types)
Added : ISO 14083 / GLEC India carbon deposit factors (novelty)
"""

try:
    import torch as _torch
    DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# ── Network ───────────────────────────────────────────────────────
NUMBER_OF_SUPPLIERS            = 3
NUMBER_OF_DISTRIBUTION_CENTERS = 4
NUMBER_OF_RETAILERS            = 5
RANDOM_SEED                    = 42

# ── Fixed geographic nodes (real South Indian logistics network) ──
GEO_NODES = {
    "S0": {"city": "Chennai",     "lat": 13.0827, "lon": 80.2707, "role": "supplier"},
    "S1": {"city": "Mumbai",      "lat": 19.0760, "lon": 72.8777, "role": "supplier"},
    "S2": {"city": "Kolkata",     "lat": 22.5726, "lon": 88.3639, "role": "supplier"},
    "D0": {"city": "Bangalore",   "lat": 12.9716, "lon": 77.5946, "role": "dc"},
    "D1": {"city": "Hyderabad",   "lat": 17.3850, "lon": 78.4867, "role": "dc"},
    "D2": {"city": "Pune",        "lat": 18.5204, "lon": 73.8567, "role": "dc"},
    "D3": {"city": "Nagpur",      "lat": 21.1458, "lon": 79.0882, "role": "dc"},
    "R0": {"city": "Coimbatore",  "lat": 11.0168, "lon": 76.9558, "role": "retailer"},
    "R1": {"city": "Wayanad",     "lat": 11.6854, "lon": 76.1320, "role": "retailer"},
    "R2": {"city": "Madurai",     "lat":  9.9252, "lon": 78.1198, "role": "retailer"},
    "R3": {"city": "Kochi",       "lat":  9.9312, "lon": 76.2673, "role": "retailer"},
    "R4": {"city": "Mysuru",      "lat": 12.2958, "lon": 76.6394, "role": "retailer"},
}

GEO_SUPPLIERS = [v | {"name": k} for k, v in GEO_NODES.items() if v["role"] == "supplier"]
GEO_DCS       = [v | {"name": k} for k, v in GEO_NODES.items() if v["role"] == "dc"]
GEO_RETAILERS = [v | {"name": k} for k, v in GEO_NODES.items() if v["role"] == "retailer"]

# ── Fixed routes (real km distances) ─────────────────────────────
# Each: (from_node, to_node, distance_km, is_primary, route_label)
FIXED_ROUTES = [
    ("S0", "D0",  347,  True,  "Chennai → Bangalore"),
    ("S0", "D1",  630,  False, "Chennai → Hyderabad (alt)"),
    ("S1", "D2",  149,  True,  "Mumbai → Pune"),
    ("S1", "D3",  839,  False, "Mumbai → Nagpur (alt)"),
    ("S2", "D1", 1625,  True,  "Kolkata → Hyderabad"),
    ("S2", "D3", 1180,  False, "Kolkata → Nagpur (alt)"),
    ("D0", "R0",  365,  True,  "Bangalore → Coimbatore"),
    ("D0", "R4",  143,  True,  "Bangalore → Mysuru"),
    ("D0", "R1",  285,  False, "Bangalore → Wayanad (alt)"),
    ("D1", "R2", 1100,  True,  "Hyderabad → Madurai"),
    ("D1", "R0", 1078,  False, "Hyderabad → Coimbatore (alt)"),
    ("D2", "R3", 1193,  True,  "Pune → Kochi"),
    ("D3", "R2", 1357,  False, "Nagpur → Madurai (alt)"),
]

# Quick lookup: (from_node, to_node) -> km
ROUTE_DISTANCE_KM = {(u, v): km for u, v, km, *_ in FIXED_ROUTES}

# Use real geo graph (True) or random abstract graph (False)
USE_GEO_ROUTES = True

# ── ISO 14083 / GLEC Framework v3.1 — Carbon Deposit Factors ─────
# Source: Smart Freight Centre India Default GHG Emission Values v1.2 (2023)
# Unit  : kg CO2e per tonne-km  (Well-to-Wheel, WTT+TTW)
CARBON_DEPOSIT_FACTORS = {
    "road": 0.0551,   # HDV Diesel — India average
    "rail": 0.0106,   # Mixed diesel+electric Indian Railways
    "air":  0.6020,   # GLEC Framework v3.1 / ICAO international
}
DEFAULT_SHIPMENT_WEIGHT_TONNES = 10.0   # LTL truck standard payload
UNITS_PER_TONNE                = 100.0  # simulation units -> tonnes
CARBON_CREDIT_PRICE_INR        = 1000.0 # ₹/tonne CO2e (India voluntary market)

# ── Episodes ──────────────────────────────────────────────────────
EPISODE_LENGTH     = 50
NUM_TRAIN_EPISODES = 2000
NUM_EVAL_EPISODES  = 30

# ── Q-Learning ────────────────────────────────────────────────────
LEARNING_RATE  = 0.25
GAMMA          = 0.95
EPSILON_START  = 1.0
EPSILON_END    = 0.02
EPSILON_DECAY  = 0.995

# ── PPO ───────────────────────────────────────────────────────────
PPO_HIDDEN_SIZE   = 64
PPO_LR            = 3e-4
PPO_GAMMA         = 0.95
PPO_CLIP_EPS      = 0.2
PPO_EPOCHS        = 4
PPO_ROLLOUT_STEPS = 128
PPO_VALUE_COEF    = 0.5
PPO_ENTROPY_COEF  = 0.01

# ── Reward ────────────────────────────────────────────────────────
CARBON_WEIGHT          = 0.5
SERVICE_PENALTY_WEIGHT = 80.0
LOCAL_REWARD_WEIGHT    = 0.4
REWARD_SCALE           = 10000.0

# ── Disruptions — 5 typed categories ─────────────────────────────
DISRUPTION_PROBABILITY        = 0.06
DISRUPTION_DURATION_MIN       = 3
DISRUPTION_DURATION_MAX       = 8
DISRUPTION_CAPACITY_REDUCTION = 0.7
DISRUPTION_CARBON_MULTIPLIER  = 2.2

DISRUPTION_TYPE_WEIGHTS = {
    "link_closure":    0.35,
    "facility_outage": 0.20,
    "fleet_breakdown": 0.15,
    "demand_spike":    0.20,
    "port_congestion": 0.10,
}
DEMAND_SPIKE_MULTIPLIER_MIN       = 2.0
DEMAND_SPIKE_MULTIPLIER_MAX       = 5.0
PORT_CONGESTION_CAPACITY_FACTOR   = 0.5
PORT_CONGESTION_CARBON_MULTIPLIER = 1.5

# ── Transport modes ───────────────────────────────────────────────
TRANSPORT_MODES = {
    "road": {"cost_factor": 1.0, "emission_factor": 0.25},
    "rail": {"cost_factor": 2.0, "emission_factor": 0.05},
    "air":  {"cost_factor": 5.0, "emission_factor": 0.70},
}
MODE_LIST = ["road", "rail", "air"]
N_MODES   = 3

# ── Supply / Demand ───────────────────────────────────────────────
BASE_DEMAND_MIN            = 8
BASE_DEMAND_MAX            = 22
DEMAND_NOISE_STD           = 2.0
SUPPLIER_RESTOCK_AMOUNT    = 40
SUPPLIER_RESTOCK_NOISE_STD = 5.0

# ── Inventory ─────────────────────────────────────────────────────
INITIAL_INVENTORY     = 50
MAX_INVENTORY         = 300
HOLDING_COST_PER_UNIT = 0.02

# ── Observation bins ──────────────────────────────────────────────
INV_BINS = 6

# ── API ───────────────────────────────────────────────────────────
API_HOST = "localhost"
API_PORT = 8000
API_URL  = f"http://{API_HOST}:{API_PORT}"

# ── Checkpointing ─────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"


# ── Demo ──────────────────────────────────────────────────────────
DEMO_EPISODES = 2
