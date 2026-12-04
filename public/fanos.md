---
name: fanos
description: "FanOS — The Hanzo-powered Fan Intelligence & Experience Operating System. Load when provisioning a fan business template (sports, music, events, creators, gaming, brands, or hanzo-growth), wiring Fan-1 (System 1 decisions) and Fan-2 (System 2 reasoning), connecting Hanzo Analytics, Insights, Commerce, and venue ticketing adapters, running HIP-1401 FanOS Evolution, or verifying G0 qualification."
license: MIT
---

# FanOS — Intelligence Operating System for Fans, Experiences & Commerce

One platform. Every fan business (including Hanzo's own growth). Built as a pure static SPA powered by **hanzo up** and Hanzo Cloud `/v1/*` APIs (zero Node server, zero Docker), combining **Fan-1 (System 1)** fast structured decisions with **Fan-2 (System 2)** deliberative reasoning.

## Progressive Discovery Hierarchy

- `architecture.md` — Multi-tenant isolation, EU residency, policy lattice (`allow < ask < deny`), and native `hanzo up` / `schema.sql` / `hanzo.yml` deploy contract
- `models/fan-1.md` — System 1 Decision Intelligence (`POST /v1/decisions`, Kai-backed, refuses text generation)
- `models/fan-2.md` — System 2 Reasoning Intelligence (`POST /v1/chat/completions`, Zen/Enso-backed, `can_authorize_transaction: false`)
- `modules/` — `revenue.md`, `fans.md`, `experiences.md`, `media.md`, `connect.md`
- `templates/` — `sports.md` (reference club), `hanzo-growth.md` (Hanzo first-party growth), `music.md`, `events.md`, `creators.md`, `gaming.md`, `brands.md`
- `evolution/` — `experiments.md`, `fitness.md`, `promotion.md` (HIP-1401 / HIP-1403)
- `integrations/` — `ticketing.md` (atomic seat-hold adapter contract), `commerce.md` (Hanzo Commerce + Analytics + Insights), `identity.md` (Hanzo IAM + GDPR consent)
- `qualification/` — `g0.md`, `security.md`, `economics.md`

## Static Deploy Quickstart (`hanzo up`)

1. Run `hanzo up --serve` to build the static SPA (`esbuild` → `dist/`) and serve it via native Go `zip.Site` with `/v1/*` proxied to Hanzo Cloud (`api.hanzo.ai`).
2. Run `hanzo up` to publish `dist/` directly to `<slug>.hanzo.app` and provision `schema.sql` on Hanzo Base.
3. Verify all 8 G0 exit gates, tenant isolation, policy boundaries, and Fan-1/Fan-2 separation.
