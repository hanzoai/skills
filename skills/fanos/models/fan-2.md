# Fan-2 (System 2) — Reasoning Intelligence

Fan-2 is FanOS's deliberative System 2 reasoning engine powered by Hanzo Zen + Enso (`POST /api/fan2/reason`).

## Capabilities

- Multi-scenario campaign design with explicit discount-cap policy checks
- Audience cohort strategy and holdout experiment design (80/20 randomized holdout)
- HIP-1401 Evolution candidate synthesis over permitted mutation surfaces

## Hard Authorization Boundary

Every Fan-2 output carries `can_authorize_transaction: false`. Submitting a Fan-2 proposal directly to `POST /api/orders` without a verified Fan-1 `allow` decision ID returns `403 Forbidden` and writes a `deny` entry to `audit_log`.
