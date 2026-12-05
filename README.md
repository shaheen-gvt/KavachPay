# KavachPay

**Team:** Snyptech  
**Track:** BFSI  
**College:** Ballari Institute of Technology and Management

KavachPay is a prototype pre-settlement risk-scoring system designed to identify potentially coerced instant-payment transactions and suspicious rapid fund movement across accounts.

## What the prototype demonstrates

- Generates synthetic examples of normal transfers, coercion scams, and mule-account bursts.
- Tracks transaction relationships in a rolling 10-minute directed graph using NetworkX.
- Calculates a transaction risk score using LightGBM when installed, with a deterministic fallback scorer otherwise.
- Returns an explainable decision: `ALLOW`, `STEP_UP_OTP`, or `SMART_ESCROW_VOUCH`.
- Provides a command-line demo and (when the API dependencies are installed) FastAPI endpoints.

## Project files

- `kavachpay_mvp.py` — single-file Python prototype.
- `requirements.txt` — Python dependencies.

## Requirements

- Python 3.10 or newer recommended.
- pip

## Setup

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the command-line demo

```bash
python kavachpay_mvp.py
```

## Run the API

```bash
uvicorn kavachpay_mvp:app --reload --port 8000
```

Then open `http://127.0.0.1:8000/docs` in a browser to try the interactive API documentation. The prototype defines `/health` and `/score` endpoints.

## Example `/score` request

```json
{
  "tx_id": "TXN-9001",
  "sender_id": "USER-01",
  "receiver_id": "PAYEE-77",
  "amount_inr": 50000,
  "is_new_payee": 1,
  "active_unknown_call": 1,
  "screen_share_active": 1,
  "typing_hesitation_score": 0.88,
  "sender_avg_amount": 3000
}
```

## Important prototype limitations

This is a demonstration prototype using synthetic data. It does not connect to real UPI or bank systems, access live phone-call or screen-sharing state, actually hold or transfer money, freeze accounts, or send SMS/family alerts. The escrow and vouch outcomes are simulated decision outputs. The model and performance targets require validation with appropriate real-world data and infrastructure before any production use.
