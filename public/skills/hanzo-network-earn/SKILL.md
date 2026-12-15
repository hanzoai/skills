---
name: hanzo-network-earn
description: "Link an MCP host as device + agent onto hanzo.network over zero-trust ZAP/Mesh, opt in (default-off, HIP-1475) to share idle compute across pools, and earn rewards."
license: MIT
---

# Hanzo Network — Link, Opt In, Earn (HIP-1475)

Link any MCP host onto **hanzo.network** as `device` + `agent` over ZAP/Mesh, keep private AI local, and optionally share bounded idle compute.

## Safety Invariants

- **Default-off**: `enabled: false` on install/login/link; local Ed25519 consent required (no remote enable).
- **Local credentials (HIP-1350)**: Personal logins/sessions never leave the host or enter shared pools.
- **Sandboxed**: `hanzoai/visor` (Linux) or Wasmtime/`hanzo-vm` (macOS/Windows)—no host/KMS/SSH mounts, wiped scratch, deny LAN/loopback egress, no mobile mining (HIP-1473).

## 1. Link Host (`device` + `agent`)

On `https://api.hanzo.ai` (OIDC `https://hanzo.ai`):

1. Auth: `hanzo auth login` or wallet (<https://hanzoskills.com/hanzo.md>).
2. `hanzo link` overlay, attach `/v1/node` (HIP-1325; browser `Origin` refused), register device-signed `device` + `agent` at `/v1/sources` (HIP-1350).

## 2. Pools, Caps & TEE Tier (HIP-1475)

Pools (`pool_allocations` sum to `100`):
- `open-research`: Open science / Zoo Labs (donated + PoUI).
- `open-source`: OSS CI/evals (20% OSS Fund, `/v1/author`).
- `free-network`: Community pool (students/builders).
- `idle-resale`: Paid overflow—up to 20% (+ TEE multiplier).

`hanzod` enforces CPU/RAM/GPU/disk/bandwidth caps + `idle_only`, `on_ac_power_only`, `max_temp_celsius`. Tiers: `public` vs `confidential-tee-io` (Blackwell/Hopper CC + SEV-SNP/TDX, `HANZO_TEE_MODE=auto|required`).

```bash
hanzo node share enable --pool open-research --idle-only --max-gpu-pct 50
hanzo node share status | pause | resume | revoke
```

## 3. Verified Settlement

Rewards bind to PoAI/PoUI proofs and QoS challenges in `/v1/node/share/ledger`. Settle via `account_credit`, `direct_payout`, or `omnichain_bridge` (<https://bridge.hanzo.ai>) to Hanzo L1 (`36963`), Lux, Zoo, Pars, EVM, Solana, BTC, TON, or XRP.

Refs: <https://hanzoskills.com/hip-1475.md> · <https://hanzoskills.com/hip-1325.md>
