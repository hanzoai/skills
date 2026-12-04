# FanOS Architecture — Tenancy, Data & Policy Boundaries

## Product Hierarchy

1. **FanOS**: White-label fan intelligence, experience, and commerce operating system (`@hanzo-apps/fanos`).
2. **Fan-1 (System 1)**: Fast structured decision model (`POST /v1/decisions`). Joins deterministic tenant policy on `allow < ask < deny`.
3. **Fan-2 (System 2)**: Deliberative reasoning model (`POST /v1/chat/completions`). Strictly advisory — never self-authorizes transactions.
4. **FanOS Evolution**: HIP-1401 / HIP-1403 guarded, evidence-driven optimization loop with immutable safety/evaluation/audit boundaries.
5. **Hanzo Cloud Platform Stack**: Static SPA (`esbuild` → `dist/`) served and deployed via `hanzo up` (Go `zip.Site` + `/v1/*` proxy to Hanzo Cloud) backed by Hanzo IAM, Base (`schema.sql`), Decision (Kai), Zen/Enso, Analytics, Insights, and Commerce — zero Node server, zero Docker.

## Tenancy & Sovereignty

- Every domain table in `schema.sql` carries `tenant_id`. Cross-tenant reads/writes are blocked at the IAM/Base boundary.
- Default EU residency: `europe-west8` (customer-isolated region).
- Full customer-sovereign JSON export per tenant.
