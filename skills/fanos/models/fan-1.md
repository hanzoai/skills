# Fan-1 (System 1) — Decision Intelligence

Fan-1 is FanOS's fast, calibrated System 1 decision engine powered by Hanzo Kai (`POST /v1/decisions`).

## Supported Structured Programs

- `yield_pricing` — Dynamic pricing and margin-floor authorization
- `offer_eligibility` — Consent-gated fan offer targeting
- `churn_retention` — Bounded retention intervention scoring
- `vip_allocation` — High-tenure / high-LTV priority inventory allocation
- `transaction_risk` — Anti-scalper velocity and order-cap enforcement
- `community_match` — Safety-gated meetup and activity matching

## Non-Negotiable Rules

1. Fan-1 is **not a text generator** and refuses free-form generation prompts (`400`).
2. Deterministic tenant policy joins model verdicts via `allow < ask < deny`; model outputs can tighten a verdict but NEVER loosen policy.
3. Every call emits an AI observability trace to Hanzo Insights (`$ai_decision`) and an immutable SHA-256 input digest to `audit_log`.
