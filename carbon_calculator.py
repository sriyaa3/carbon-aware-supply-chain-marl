"""
carbon_calculator.py — ISO 14083 / GLEC Framework v3.1 Carbon Deposit Engine

Scientific novelty: converts the simulation's abstract emission scores into
real-world kg CO2e deposits using India-specific emission intensity factors.

Standard : ISO 14083:2023 (GHG emissions from transport chain operations)
Framework: GLEC Framework v3.1 aligned with ISO 14083
Source   : Smart Freight Centre India Default GHG Emission Values v1.2 (2023)

Core formula (ISO 14083):
  CO2 Deposit (kg) = Distance (km) × Weight (tonnes) × Emission Intensity (kg CO2e/tonne-km)

Usage:
  from carbon_calculator import CarbonCalculator, CarbonLedger
  calc   = CarbonCalculator()
  ledger = CarbonLedger()
  ...
  deposit = calc.shipment_deposit("S0", "D0", "road", units_shipped=30)
  ledger.record(deposit)
  ...
  print(ledger.summary())
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import config


# ─────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────

@dataclass
class ShipmentDeposit:
    """Carbon deposit for a single shipment on one route."""
    from_node:       str
    to_node:         str
    mode:            str
    distance_km:     float
    units_shipped:   float
    weight_tonnes:   float
    deposit_kg:      float    # kg CO2e deposited
    deposit_inr:     float    # monetary cost at carbon credit price
    carbon_multiplier: float  # 1.0 normal, >1.0 during disruption
    step:            int = 0

    @property
    def deposit_tonnes(self) -> float:
        return self.deposit_kg / 1000.0


@dataclass
class StepDeposit:
    """All shipment deposits aggregated for one simulation step."""
    step:           int
    shipments:      List[ShipmentDeposit] = field(default_factory=list)

    @property
    def total_kg(self) -> float:
        return sum(s.deposit_kg for s in self.shipments)

    @property
    def total_inr(self) -> float:
        return sum(s.deposit_inr for s in self.shipments)

    @property
    def by_mode(self) -> Dict[str, float]:
        out = {"road": 0.0, "rail": 0.0, "air": 0.0}
        for s in self.shipments:
            out[s.mode] = out.get(s.mode, 0.0) + s.deposit_kg
        return out

    def to_dict(self) -> dict:
        return {
            "step":         self.step,
            "total_kg":     round(self.total_kg, 3),
            "total_inr":    round(self.total_inr, 2),
            "by_mode":      {k: round(v, 3) for k, v in self.by_mode.items()},
            "n_shipments":  len(self.shipments),
        }


@dataclass
class ComparisonReport:
    """Carbon deposit comparison across policies."""
    policies:           List[str]
    mean_deposit_kg:    Dict[str, float]
    std_deposit_kg:     Dict[str, float]
    mean_cost_inr:      Dict[str, float]
    mean_sim_cost:      Dict[str, float]   # simulation cost units
    mean_service_level: Dict[str, float]
    baseline_policy:    str = "COST"

    def saving_vs_baseline(self, policy: str) -> Tuple[float, float]:
        """Returns (absolute_kg_saved, pct_saved) vs baseline."""
        base = self.mean_deposit_kg.get(self.baseline_policy, 1.0)
        curr = self.mean_deposit_kg.get(policy, 0.0)
        saved_kg = base - curr
        pct      = (saved_kg / base * 100) if base > 0 else 0.0
        return round(saved_kg, 2), round(pct, 1)

    def to_dict(self) -> dict:
        rows = {}
        for p in self.policies:
            saved_kg, saved_pct = self.saving_vs_baseline(p)
            rows[p] = {
                "mean_deposit_kg":     round(self.mean_deposit_kg.get(p, 0), 2),
                "std_deposit_kg":      round(self.std_deposit_kg.get(p, 0), 2),
                "mean_cost_inr":       round(self.mean_cost_inr.get(p, 0), 2),
                "mean_sim_cost":       round(self.mean_sim_cost.get(p, 0), 2),
                "mean_service_level":  round(self.mean_service_level.get(p, 0), 1),
                "saved_vs_baseline_kg":  saved_kg,
                "saved_vs_baseline_pct": saved_pct,
            }
        return rows


# ─────────────────────────────────────────────────────────────────
# Calculator
# ─────────────────────────────────────────────────────────────────

class CarbonCalculator:
    """
    Computes ISO 14083-compliant carbon deposits for the supply chain.

    Uses India-specific GLEC emission intensity values from config.
    Falls back to Haversine distance if route not in FIXED_ROUTES.
    """

    def __init__(self,
                 factors: Optional[Dict[str, float]] = None,
                 units_per_tonne: float = config.UNITS_PER_TONNE,
                 credit_price_inr: float = config.CARBON_CREDIT_PRICE_INR):
        self.factors          = factors or config.CARBON_DEPOSIT_FACTORS
        self.units_per_tonne  = units_per_tonne
        self.credit_price_inr = credit_price_inr

    # ── Distance lookup ───────────────────────────────────────────

    def route_distance_km(self, from_node: str, to_node: str,
                          fallback_km: Optional[float] = None) -> float:
        """
        Return real-world km for this route.
        Priority: FIXED_ROUTES lookup -> Haversine from GEO_NODES -> fallback_km.
        """
        # 1. Exact match in FIXED_ROUTES
        dist = config.ROUTE_DISTANCE_KM.get((from_node, to_node))
        if dist is not None:
            return float(dist)

        # 2. Haversine from geo coordinates
        gn = config.GEO_NODES
        if from_node in gn and to_node in gn:
            return self._haversine(
                gn[from_node]["lat"], gn[from_node]["lon"],
                gn[to_node]["lat"],   gn[to_node]["lon"]
            )

        # 3. Caller-supplied fallback (e.g. edge["distance"] from env)
        if fallback_km is not None:
            return float(fallback_km)

        return 500.0  # last resort default

    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in km."""
        R = 6371.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi       = math.radians(lat2 - lat1)
        dlam       = math.radians(lon2 - lon1)
        a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
        return R * 2 * math.asin(math.sqrt(a))

    # ── Per-shipment deposit ──────────────────────────────────────

    def shipment_deposit(self,
                         from_node:          str,
                         to_node:            str,
                         mode:               str,
                         units_shipped:      float,
                         carbon_multiplier:  float = 1.0,
                         fallback_km:        Optional[float] = None,
                         step:               int = 0) -> ShipmentDeposit:
        """
        ISO 14083 deposit for one shipment.

        deposit_kg = distance_km × weight_tonnes × emission_intensity × disruption_multiplier
        """
        distance_km   = self.route_distance_km(from_node, to_node, fallback_km)
        weight_tonnes = units_shipped / self.units_per_tonne
        intensity     = self.factors.get(mode, self.factors["road"])
        deposit_kg    = distance_km * weight_tonnes * intensity * carbon_multiplier
        deposit_inr   = (deposit_kg / 1000.0) * self.credit_price_inr   # kg -> tonne

        return ShipmentDeposit(
            from_node=from_node,
            to_node=to_node,
            mode=mode,
            distance_km=round(distance_km, 1),
            units_shipped=units_shipped,
            weight_tonnes=round(weight_tonnes, 4),
            deposit_kg=round(deposit_kg, 4),
            deposit_inr=round(deposit_inr, 4),
            carbon_multiplier=carbon_multiplier,
            step=step,
        )

    def step_deposit(self,
                     shipments: List[Tuple],  # [(from, to, mode, qty, cm, dist_km)]
                     step: int = 0) -> StepDeposit:
        """
        Compute deposits for all shipments in one environment step.

        shipments: list of (from_node, to_node, mode, units_shipped,
                            carbon_multiplier, fallback_km)
        """
        sd = StepDeposit(step=step)
        for item in shipments:
            fn, tn, mode, qty, cm, dist = item
            sd.shipments.append(
                self.shipment_deposit(fn, tn, mode, qty, cm, dist, step))
        return sd


# ─────────────────────────────────────────────────────────────────
# Carbon Ledger — tracks deposits across an episode
# ─────────────────────────────────────────────────────────────────

class CarbonLedger:
    """
    Accumulates carbon deposits step by step across a full episode.

    Usage:
        ledger = CarbonLedger()
        ledger.record(step_deposit)
        ...
        print(ledger.summary())
    """

    def __init__(self):
        self._steps: List[StepDeposit] = []

    def record(self, step_deposit: StepDeposit) -> None:
        self._steps.append(step_deposit)

    def reset(self) -> None:
        self._steps.clear()

    # ── Aggregates ────────────────────────────────────────────────

    @property
    def total_kg(self) -> float:
        return sum(s.total_kg for s in self._steps)

    @property
    def total_tonnes(self) -> float:
        return self.total_kg / 1000.0

    @property
    def total_inr(self) -> float:
        return sum(s.total_inr for s in self._steps)

    @property
    def step_kg_history(self) -> List[float]:
        return [round(s.total_kg, 3) for s in self._steps]

    @property
    def cumulative_kg_history(self) -> List[float]:
        out = []; running = 0.0
        for s in self._steps:
            running += s.total_kg
            out.append(round(running, 3))
        return out

    def by_mode(self) -> Dict[str, float]:
        totals = {"road": 0.0, "rail": 0.0, "air": 0.0}
        for s in self._steps:
            for mode, kg in s.by_mode.items():
                totals[mode] = totals.get(mode, 0.0) + kg
        return {k: round(v, 3) for k, v in totals.items()}

    def last_step(self) -> Optional[StepDeposit]:
        return self._steps[-1] if self._steps else None

    def summary(self) -> dict:
        return {
            "total_kg":          round(self.total_kg, 3),
            "total_tonnes":      round(self.total_tonnes, 6),
            "total_inr":         round(self.total_inr, 2),
            "by_mode_kg":        self.by_mode(),
            "n_steps":           len(self._steps),
            "mean_per_step_kg":  round(self.total_kg / max(1, len(self._steps)), 3),
        }

    def to_dict_list(self) -> List[dict]:
        return [s.to_dict() for s in self._steps]

    # ── Comparison ────────────────────────────────────────────────

    def saving_vs(self, other: "CarbonLedger") -> dict:
        """
        Compute savings of THIS ledger vs another (the 'other' is the baseline).
        Positive saved_kg = this ledger deposited LESS CO2.
        """
        saved_kg = other.total_kg - self.total_kg
        pct      = (saved_kg / other.total_kg * 100) if other.total_kg > 0 else 0.0
        return {
            "saved_kg":  round(saved_kg, 3),
            "saved_pct": round(pct, 1),
            "saved_inr": round(saved_kg / 1000.0 * config.CARBON_CREDIT_PRICE_INR, 2),
        }


# ─────────────────────────────────────────────────────────────────
# Policy comparison helper
# ─────────────────────────────────────────────────────────────────

def build_comparison_report(policy_stats: Dict[str, dict],
                             baseline: str = "COST") -> ComparisonReport:
    """
    Build a ComparisonReport from aggregated per-policy stats.

    policy_stats: { policy_name -> {"deposit_kg": list, "sim_cost": list,
                                    "service_level": list} }
    """
    import numpy as np

    policies = list(policy_stats.keys())

    mean_dep  = {}
    std_dep   = {}
    mean_inr  = {}
    mean_cost = {}
    mean_svc  = {}

    for p, stats in policy_stats.items():
        deps = stats.get("deposit_kg", [0.0])
        mean_dep[p]  = float(np.mean(deps))
        std_dep[p]   = float(np.std(deps))
        mean_inr[p]  = mean_dep[p] / 1000.0 * config.CARBON_CREDIT_PRICE_INR
        mean_cost[p] = float(np.mean(stats.get("sim_cost", [0.0])))
        mean_svc[p]  = float(np.mean(stats.get("service_level", [0.0])))

    return ComparisonReport(
        policies=policies,
        mean_deposit_kg=mean_dep,
        std_deposit_kg=std_dep,
        mean_cost_inr=mean_inr,
        mean_sim_cost=mean_cost,
        mean_service_level=mean_svc,
        baseline_policy=baseline,
    )
