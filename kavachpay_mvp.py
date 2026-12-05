"""
KavachPay — Pre-Settlement Voice-Scam & Multi-Hop Mule-Ring Shield
Team: Snyptech | College: Ballari Institute of Technology and Management | Track: BFSI

Single-file Round 1 prototype combining:
1. Synthetic transaction & mule-ring generator (normal, digital-arrest scam, rapid fan-out mule burst)
2. 10-minute sliding directed graph tracker (NetworkX) for fan-out mule cluster detection
3. Edge coercion & behavioral risk scoring engine with explainable reason codes (LightGBM + SHAP / fallback)
4. FastAPI pre-settlement scoring server (/score, /simulate, /health) + standalone CLI demo mode

Run CLI demo:
    python kavachpay_mvp.py

Run FastAPI server (requires: pip install fastapi uvicorn pydantic networkx lightgbm shap numpy):
    uvicorn kavachpay_mvp:app --reload --port 8000
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import Any, Deque, Dict, List, Optional, Tuple

import networkx as nx

# Optional ML / API dependencies with graceful fallback so the file runs anywhere
try:
    import numpy as np
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


# ==============================================================================
# 1. DATA MODELS
# ==============================================================================

@dataclass
class TransactionEvent:
    tx_id: str
    timestamp: float
    sender_id: str
    receiver_id: str
    amount_inr: float
    is_new_payee: int               # 1 if first-time recipient, else 0
    active_unknown_call: int        # 1 if on active call with non-contact during PIN entry
    screen_share_active: int        # 1 if remote-access/screen-share app active
    typing_hesitation_score: float  # 0.0 (calm/normal) to 1.0 (panicked/coerced cadence)
    sender_avg_amount: float        # Historical baseline transfer amount for sender


@dataclass
class RiskDecision:
    tx_id: str
    risk_score: float               # 0 to 100
    action: str                     # ALLOW | STEP_UP_OTP | SMART_ESCROW_VOUCH
    latency_ms: float
    graph_fan_out_10m: int
    graph_velocity_10m: float
    reasons: List[str]
    escrow_hold_minutes: int = 0
    vouch_alert_sent: bool = False


# ==============================================================================
# 2. SLIDING 10-MINUTE MULE GRAPH ENGINE (NETWORKX)
# ==============================================================================

class SlidingMuleGraph:
    """Maintains a 10-minute sliding directed transaction graph to spot rapid fan-out mule rings."""

    def __init__(self, window_seconds: int = 600):
        self.window_seconds = window_seconds
        self.events: Deque[TransactionEvent] = deque()
        self.graph = nx.DiGraph()

    def _evict_expired(self, now_ts: float) -> None:
        cutoff = now_ts - self.window_seconds
        while self.events and self.events[0].timestamp < cutoff:
            old = self.events.popleft()
            if self.graph.has_edge(old.sender_id, old.receiver_id):
                edge_data = self.graph[old.sender_id][old.receiver_id]
                edge_data["count"] -= 1
                edge_data["amount"] -= old.amount_inr
                if edge_data["count"] <= 0:
                    self.graph.remove_edge(old.sender_id, old.receiver_id)
            for node in (old.sender_id, old.receiver_id):
                if node in self.graph and self.graph.degree(node) == 0:
                    self.graph.remove_node(node)

    def inspect_and_record(self, tx: TransactionEvent, record: bool = True) -> Dict[str, Any]:
        self._evict_expired(tx.timestamp)

        sender_out_deg = self.graph.out_degree(tx.sender_id) if tx.sender_id in self.graph else 0
        receiver_in_deg = self.graph.in_degree(tx.receiver_id) if tx.receiver_id in self.graph else 0
        receiver_out_deg = self.graph.out_degree(tx.receiver_id) if tx.receiver_id in self.graph else 0

        # Total outward volume from sender in last 10 mins
        sender_out_vol = 0.0
        if tx.sender_id in self.graph:
            for _, _, data in self.graph.out_edges(tx.sender_id, data=True):
                sender_out_vol += data.get("amount", 0.0)

        # Detect multi-hop chain (someone paid sender recently, and sender is rapidly forwarding)
        sender_in_deg = self.graph.in_degree(tx.sender_id) if tx.sender_id in self.graph else 0
        is_pass_through_hop = 1 if (sender_in_deg >= 1 and sender_out_deg >= 1) else 0

        if record:
            self.events.append(tx)
            if self.graph.has_edge(tx.sender_id, tx.receiver_id):
                self.graph[tx.sender_id][tx.receiver_id]["count"] += 1
                self.graph[tx.sender_id][tx.receiver_id]["amount"] += tx.amount_inr
            else:
                self.graph.add_edge(tx.sender_id, tx.receiver_id, count=1, amount=tx.amount_inr)

        return {
            "sender_out_deg_10m": sender_out_deg,
            "receiver_in_deg_10m": receiver_in_deg,
            "receiver_out_deg_10m": receiver_out_deg,
            "sender_out_vol_10m": sender_out_vol,
            "is_pass_through_hop": is_pass_through_hop,
        }


# ==============================================================================
# 3. SYNTHETIC DATASET GENERATOR (NORMAL, COERCION SCAM, MULE BURST)
# ==============================================================================

def generate_synthetic_training_data(n_samples: int = 1200, seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(seed)
    X: List[List[float]] = []
    y: List[int] = []

    for i in range(n_samples):
        mode = rng.choices(["normal", "coercion_scam", "mule_burst"], weights=[0.72, 0.16, 0.12])[0]

        if mode == "normal":
            amt_ratio = rng.uniform(0.2, 2.2)
            is_new = rng.choices([0, 1], weights=[0.85, 0.15])[0]
            unknown_call = 0
            screen_share = 0
            hesitation = rng.uniform(0.05, 0.35)
            out_deg = rng.randint(0, 1)
            in_deg_rx = rng.randint(0, 2)
            pass_through = 0
            label = 0
        elif mode == "coercion_scam":
            amt_ratio = rng.uniform(4.5, 18.0)
            is_new = 1
            unknown_call = 1
            screen_share = rng.choices([1, 0], weights=[0.75, 0.25])[0]
            hesitation = rng.uniform(0.65, 0.98)
            out_deg = rng.randint(0, 2)
            in_deg_rx = rng.randint(1, 5)
            pass_through = rng.choices([0, 1], weights=[0.7, 0.3])[0]
            label = 1
        else:  # mule_burst
            amt_ratio = rng.uniform(3.0, 15.0)
            is_new = 1
            unknown_call = rng.choices([0, 1], weights=[0.7, 0.3])[0]
            screen_share = 0
            hesitation = rng.uniform(0.10, 0.50)
            out_deg = rng.randint(3, 8)
            in_deg_rx = rng.randint(2, 7)
            pass_through = 1
            label = 1

        X.append([
            amt_ratio,
            float(is_new),
            float(unknown_call),
            float(screen_share),
            hesitation,
            float(out_deg),
            float(in_deg_rx),
            float(pass_through),
        ])
        y.append(label)

    return X, y


# ==============================================================================
# 4. PRE-SETTLEMENT RISK SCORER (LIGHTGBM + SHAP + POLICY ROUTER)
# ==============================================================================

FEATURE_NAMES = [
    "amount_vs_baseline_ratio",
    "is_new_payee",
    "active_unknown_call",
    "screen_share_active",
    "typing_hesitation_score",
    "sender_out_deg_10m",
    "receiver_in_deg_10m",
    "is_pass_through_hop",
]

REASON_LABELS = {
    "amount_vs_baseline_ratio": "High transfer amount vs user baseline",
    "is_new_payee": "First-time / unverified payee",
    "active_unknown_call": "Active voice call with unknown number during PIN entry",
    "screen_share_active": "Screen-sharing / remote-access session active",
    "typing_hesitation_score": "Anomalous typing hesitation / coercion cadence",
    "sender_out_deg_10m": "Rapid 10-min fan-out burst across multiple accounts",
    "receiver_in_deg_10m": "Payee receiving clustered inflows (suspected mule hub)",
    "is_pass_through_hop": "Multi-hop pass-through laundering pattern detected",
}


class KavachPayEngine:
    def __init__(self):
        self.mule_graph = SlidingMuleGraph(window_seconds=600)
        self.model = None
        self.explainer = None
        self._train_model()

    def _train_model(self) -> None:
        if not HAS_LGBM:
            return
        X_list, y_list = generate_synthetic_training_data(n_samples=1500)
        X_np = np.array(X_list, dtype=np.float32)
        y_np = np.array(y_list, dtype=np.int32)
        self.model = lgb.LGBMClassifier(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
            verbose=-1,
        )
        self.model.fit(X_np, y_np)
        if HAS_SHAP:
            try:
                self.explainer = shap.TreeExplainer(self.model)
            except Exception:
                self.explainer = None

    def score_transaction(self, tx: TransactionEvent) -> RiskDecision:
        t0 = time.perf_counter()
        g_stats = self.mule_graph.inspect_and_record(tx, record=True)

        amt_ratio = min(tx.amount_inr / max(tx.sender_avg_amount, 100.0), 25.0)
        feats = [
            amt_ratio,
            float(tx.is_new_payee),
            float(tx.active_unknown_call),
            float(tx.screen_share_active),
            float(tx.typing_hesitation_score),
            float(g_stats["sender_out_deg_10m"]),
            float(g_stats["receiver_in_deg_10m"]),
            float(g_stats["is_pass_through_hop"]),
        ]

        reasons: List[str] = []
        if HAS_LGBM and self.model is not None:
            x_arr = np.array([feats], dtype=np.float32)
            prob = float(self.model.predict_proba(x_arr)[0][1])
            risk_score = round(prob * 100.0, 1)

            if self.explainer is not None:
                shap_vals = self.explainer.shap_values(x_arr)
                vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
                ranked = sorted(zip(FEATURE_NAMES, vals, feats), key=lambda item: item[1], reverse=True)
                for fname, sval, fval in ranked[:3]:
                    if sval > 0.15 and fval > 0:
                        reasons.append(f"{REASON_LABELS[fname]} (+{sval:.2f} SHAP)")
        else:
            # Deterministic calibrated fallback if lightgbm is not installed
            raw = (
                28.0 * tx.active_unknown_call
                + 26.0 * tx.screen_share_active
                + 14.0 * tx.is_new_payee
                + 15.0 * max(0.0, tx.typing_hesitation_score - 0.4)
                + 9.0 * min(g_stats["sender_out_deg_10m"], 4)
                + 12.0 * g_stats["is_pass_through_hop"]
                + min(amt_ratio * 1.2, 15.0)
            )
            risk_score = round(min(max(raw, 2.0), 99.0), 1)

        if not reasons:
            if tx.active_unknown_call:
                reasons.append(REASON_LABELS["active_unknown_call"])
            if tx.screen_share_active:
                reasons.append(REASON_LABELS["screen_share_active"])
            if g_stats["sender_out_deg_10m"] >= 2 or g_stats["is_pass_through_hop"]:
                reasons.append(REASON_LABELS["sender_out_deg_10m"])
            if tx.is_new_payee and amt_ratio > 3.0:
                reasons.append(REASON_LABELS["amount_vs_baseline_ratio"])
            if not reasons:
                reasons.append("Normal behavioral cadence & trusted graph neighborhood")

        # Policy Router
        if risk_score >= 70.0:
            action = "SMART_ESCROW_VOUCH"
            escrow_mins = 15
            vouch_sent = True
        elif risk_score >= 35.0:
            action = "STEP_UP_OTP"
            escrow_mins = 0
            vouch_sent = False
        else:
            action = "ALLOW"
            escrow_mins = 0
            vouch_sent = False

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RiskDecision(
            tx_id=tx.tx_id,
            risk_score=risk_score,
            action=action,
            latency_ms=latency_ms,
            graph_fan_out_10m=g_stats["sender_out_deg_10m"],
            graph_velocity_10m=round(g_stats["sender_out_vol_10m"] + tx.amount_inr, 2),
            reasons=reasons,
            escrow_hold_minutes=escrow_mins,
            vouch_alert_sent=vouch_sent,
        )


# ==============================================================================
# 5. FASTAPI ENDPOINTS (IF FASTAPI INSTALLED)
# ==============================================================================

engine = KavachPayEngine()

if HAS_FASTAPI:
    app = FastAPI(
        title="KavachPay Pre-Settlement Risk API",
        description="Real-time voice-scam coercion & multi-hop mule-ring shield (Team Snyptech)",
        version="0.1.0",
    )

    class ScoreRequest(BaseModel):
        tx_id: str = Field(..., example="TXN-9001")
        sender_id: str = Field(..., example="USER-RAMESH-01")
        receiver_id: str = Field(..., example="MULE-ACC-77")
        amount_inr: float = Field(..., gt=0, example=50000.0)
        is_new_payee: int = Field(0, ge=0, le=1)
        active_unknown_call: int = Field(0, ge=0, le=1)
        screen_share_active: int = Field(0, ge=0, le=1)
        typing_hesitation_score: float = Field(0.2, ge=0.0, le=1.0)
        sender_avg_amount: float = Field(3000.0, gt=0)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "KavachPay",
            "team": "Snyptech",
            "lgbm_enabled": HAS_LGBM,
            "shap_enabled": HAS_SHAP,
        }

    @app.post("/score")
    def score_endpoint(req: ScoreRequest) -> Dict[str, Any]:
        tx = TransactionEvent(
            tx_id=req.tx_id,
            timestamp=time.time(),
            sender_id=req.sender_id,
            receiver_id=req.receiver_id,
            amount_inr=req.amount_inr,
            is_new_payee=req.is_new_payee,
            active_unknown_call=req.active_unknown_call,
            screen_share_active=req.screen_share_active,
            typing_hesitation_score=req.typing_hesitation_score,
            sender_avg_amount=req.sender_avg_amount,
        )
        decision = engine.score_transaction(tx)
        return asdict(decision)


# ==============================================================================
# 6. STANDALONE CLI SIMULATION (RUNS DIRECTLY WITH `python kavachpay_mvp.py`)
# ==============================================================================

def run_demo() -> None:
    print("=" * 72)
    print("KavachPay Pre-Settlement Risk Engine — Round 1 Prototype Demo")
    print("Team: Snyptech | College: Ballari Institute of Technology and Management")
    print("=" * 72)

    now = time.time()
    demo_scenarios = [
        TransactionEvent(
            tx_id="TXN-101 (Normal Transfer)",
            timestamp=now,
            sender_id="ACC-PRIYA",
            receiver_id="ACC-GROCERY",
            amount_inr=1200.0,
            is_new_payee=0,
            active_unknown_call=0,
            screen_share_active=0,
            typing_hesitation_score=0.15,
            sender_avg_amount=2500.0,
        ),
        TransactionEvent(
            tx_id="TXN-102 ('Digital Arrest' Scam Call)",
            timestamp=now + 5,
            sender_id="ACC-RAMESH",
            receiver_id="ACC-MULE-01",
            amount_inr=50000.0,
            is_new_payee=1,
            active_unknown_call=1,
            screen_share_active=1,
            typing_hesitation_score=0.88,
            sender_avg_amount=3000.0,
        ),
        # Rapid fan-out hops from ACC-MULE-01 within 30 seconds
        TransactionEvent(
            tx_id="TXN-103 (Mule Hop 1)",
            timestamp=now + 12,
            sender_id="ACC-MULE-01",
            receiver_id="ACC-MULE-02",
            amount_inr=20000.0,
            is_new_payee=1,
            active_unknown_call=0,
            screen_share_active=0,
            typing_hesitation_score=0.20,
            sender_avg_amount=2000.0,
        ),
        TransactionEvent(
            tx_id="TXN-104 (Mule Hop 2)",
            timestamp=now + 18,
            sender_id="ACC-MULE-01",
            receiver_id="ACC-MULE-03",
            amount_inr=15000.0,
            is_new_payee=1,
            active_unknown_call=0,
            screen_share_active=0,
            typing_hesitation_score=0.22,
            sender_avg_amount=2000.0,
        ),
        TransactionEvent(
            tx_id="TXN-105 (Mule Hop 3 — Ring Severed)",
            timestamp=now + 24,
            sender_id="ACC-MULE-01",
            receiver_id="ACC-MULE-04",
            amount_inr=15000.0,
            is_new_payee=1,
            active_unknown_call=0,
            screen_share_active=0,
            typing_hesitation_score=0.25,
            sender_avg_amount=2000.0,
        ),
    ]

    for tx in demo_scenarios:
        res = engine.score_transaction(tx)
        print(f"
[{res.tx_id}]")
        print(f"  Risk Score : {res.risk_score} / 100   |   Action: {res.action}   |   Latency: {res.latency_ms} ms")
        if res.escrow_hold_minutes:
            print(f"  Protection : Held in {res.escrow_hold_minutes}-min Smart Cooling Escrow | Family Vouch Sent: {res.vouch_alert_sent}")
        print(f"  Reasons    : {', '.join(res.reasons)}")


if __name__ == "__main__":
    run_demo()
