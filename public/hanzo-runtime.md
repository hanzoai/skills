---
name: hanzo-runtime
description: "HIP-1476 unified Rust agent runtime (hanzo-mcp / libhanzo_mcp): shell-first exec, native Rust CDP/ZAP browser, native OS computer I/O, runtime permissions and SecretScrubber, with MCP interop edge."
license: MIT
---

# Hanzo Runtime (HIP-1476)

Single native Rust runtime (`hanzo-mcp` / `libhanzo_mcp`) across macOS, Windows, Linux, `hanzo dev`, Desktop, CLI, and cloud sandboxes—no Python MCP or Node/Playwright sidecars on the hot path.

## Shell-First Surface (<=1,024-Token Prompt)

- **`exec`**: Stateful PTY/shell gated by `hanzo-shell` (`allow` | `ask` | `deny`), with `hanzo` CLI and OS tools on `PATH`. Helpers (`fs`, `code`, `git`, `hanzo`, `memory`, `kai`, `tracker`) run via CLI or RPC without schema bloat.
- **`browser`**: Uses registered Hanzo extension over `zapd` (signed-in sessions, `@eN` refs, WebMCP); falls back to native Rust headless CDP over WebSocket (`127.0.0.1`, ephemeral port, isolated profile).
- **`computer`**: In-process OS capture/input (macOS Quartz/CoreGraphics, Windows Win32/DXGI, Linux X11/Wayland portal) returning downscaled PNG/JPEG.

## Runtime-Enforced Permissions

1. **AST Gate (`hanzo-shell`)**: Classifies commands (`allow` | `ask` | `deny`) scoped to workspace roots.
2. **Sandbox**: OS sandboxes / Visor (HIP-1343) enforce filesystem, syscall, and network boundaries.
3. **Secrets (`SecretScrubber`)**: KMS secrets inject into child env/headers (models see KMS paths only); scrubs `hk_`, `sk_`, `pk_`, JWTs, PEMs, and cloud/KMS tokens from outputs and trajectories.
4. **IAM & Kai**: Live IAM tokens (`hanzo auth` / `--as <org>`), Kai policy enforcement, tamper-evident audit logs.

## MCP Edge & Memory

- **Internal**: In-process Rust or local `zapd` binary RPC—zero JSON-RPC schema tax.
- **External**: `hanzo mcp` (`npx -y hanzo mcp`) serves MCP 2025-11-25 over stdio/HTTP (HIP-0300).
- **Memory**: Procedures live in Zen 7 weights; org APIs, repos, and external MCPs load via `hanzo-trigram`, `hanzo-memory`, and adapters.

Refs: <https://hanzoskills.com/hip-1476.md> · <https://hanzoskills.com/hanzo-mcp.md> · <https://hanzoskills.com/hanzo.md>
