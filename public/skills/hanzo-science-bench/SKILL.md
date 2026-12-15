---
name: hanzo-science-bench
description: "Run the zero-Python 1->19 MCP tool ablation sweep via native hanzo-mcp bench or hanzod/HTTP/ZAP APIs and submit signed Pareto receipts to /v1/research."
license: MIT
---

# Hanzo Science Bench (`1->19` Tool Ablation)

Measure the Pareto-optimal MCP tool subset across 6 tiers with zero Python—native `hanzo-mcp` or HTTP/ZAP APIs for community, Fable, Claude, Cursor, Codex, and `hanzod`.

## Tiers

| Tier | Tools | Role |
|---|---|---|
| `T1` | `exec` | Pure shell |
| `T3` | `exec,browser,computer` | Shell + multimodal |
| `T5` | `exec,fs,browser,computer,hanzo` | HIP-1476 core |
| `T8` | `exec,fs,code,git,browser,computer,skills,hanzo` | Dev + skills |
| `T12` | `exec,fs,code,git,fetch,workspace,browser,computer,kai,memory,skills,hanzo` | Full workspace |
| `T19` | All 19 canonical tools | Complete MCP |

## 1. Native 1-Command Sweep

Auth: `hanzo auth login` or `HANZO_API_KEY`.

```bash
# Offline inspection
hanzo-mcp bench --tiers T1,T3,T5,T8,T12,T19 --model <model> --dry-run ./science-run.json

# Live sweep + submit
hanzo-mcp bench --tiers T1,T3,T5,T8,T12,T19 --model <model> --pool open-research --submit
```

## 2. Native API & MCP

- **`hanzod`** (`http://127.0.0.1:3690` or `hanzod.zap.sock`): `/v1/node` (hardware probe), `/v1/node/share-policy` (local opt-in), `/v1/research/harnesses`, `/v1/research/bench` (tier runs + signing).
- **Science API**: `POST https://api.hanzo.ai/v1/research/{benchmarks,runs,artifacts}` (`Bearer $HANZO_API_KEY`, `pool: "open-research"`).
- **MCP**: `hanzo(service="mesh", action=...)` for status, policy, and receipts.

## Invariants (HIP-1475 / 1476 / 1477)

- **Default-off consent**: `enabled: false` by default; no remote opt-in without local Ed25519/ML-DSA consent.
- **Zero secret leaks**: `hanzo-shell` AST gate + `SecretScrubber` (`scrub_verified: true`) redact keys/tokens/JWTs/PEMs and abort on leaks; host credentials never leave the node.
- **Scoring**: `schema_tokens = len(tools_list_json) / 4`; `pareto = pass_at_1 / log2(1 + schema_tokens / 256)`.
