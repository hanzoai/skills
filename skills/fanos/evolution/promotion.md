# FanOS Evolution — Qualification, Immutability & Rollback

1. `POST /api/evolution/propose` rejects mutations to immutable boundaries (`visor.sandbox`, `gate.holdout`, `audit.ledger`, `policy.boundaries`) with `403`.
2. `POST /api/evolution/evaluate` scores candidates on the prospectively frozen holdout gate.
3. `POST /api/evolution/promote` requires `status === "qualified"`, `l1_safety_pass === true`, and stages `rollback_ref`.
4. `POST /api/evolution/rollback` deterministically restores the prior champion.
