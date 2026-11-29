# Hanzo starter blueprints

Each blueprint is a HIP-1471 WorkspaceBlueprint, published as the artifact of a
HIP-1335 `pack` listing whose hash is the blueprint's digest. Every skill it
carries is a `skill` listing pinned by the sha256 of its SKILL.md. A published
version never changes; a change is a new version.

These are skill packs: guidance an agent follows. They name no agents, models or
routines yet; those arrive with the first agent and its model (hanzoai/bot#95,
hanzoai/engine#163).

| Blueprint | Version | Local | Hybrid | Sovereign | Cloud | Default |
| --- | --- | --- | --- | --- | --- | --- |
| Business (`business`) | 1.0.0 | no | yes | yes | yes | cloud |
| Personal (`personal`) | 1.0.0 | yes | yes | yes | yes | local |

## Business 1.0.0

Personal's skills plus operations, finance, sales, marketing, support and legal. The team skills do their work through Hanzo platform tools (books, CRM, commerce), so it is offered where those run: Hanzo Cloud, hybrid, or a sovereign self-hosted Hanzo deployment. Not local: offline, those tools are unavailable.

- Licence: MIT
- Digest: `sha256:52b5853d93199eb726cc3e040382137159e817b8f5e9cc0144a51e22dfa78f94`
- Blueprint: https://hanzoskills.com/blueprints/business-1.0.0.json
- Pack listing: https://hanzoskills.com/listings/pack/business-1.0.0.json
- Asks for: no permissions
- Skills: `edu` 1.0.0, `lang` 1.0.0, `doc` 1.0.0, `opera` 1.0.0, `fin` 1.0.0, `sal` 1.0.0, `mark` 1.0.0, `su` 1.0.0, `law` 1.0.0

## Personal 1.0.0

Writing, translation and teaching guidance for one person. The skills are instructions an agent follows, so they work with no account and no network; any platform tool they mention reports itself unavailable offline.

- Licence: MIT
- Digest: `sha256:909d9b4d4905c3bf76ceae96ccb598b36ab55290cf9eba2b63a5fe060ac92b20`
- Blueprint: https://hanzoskills.com/blueprints/personal-1.0.0.json
- Pack listing: https://hanzoskills.com/listings/pack/personal-1.0.0.json
- Asks for: no permissions
- Skills: `edu` 1.0.0, `lang` 1.0.0, `doc` 1.0.0
