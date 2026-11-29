# Hanzo starter blueprints

Each blueprint is a HIP-1471 WorkspaceBlueprint, published as the artifact of a
HIP-1335 `pack` listing whose hash is the blueprint's digest. Every skill it
carries is a `skill` listing pinned by the sha256 of its SKILL.md. A published
version never changes; a change is a new version.

| Blueprint | Version | Local | Hybrid | Sovereign | Cloud | Default | Needs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Personal (`personal`) | 1.0.0 | yes | yes | yes | yes | local | nothing |
| Business (`business`) | 1.0.0 | no | yes | yes | yes | cloud | personal 1.0.0 |

## Personal 1.0.0

A private assistant for one person: teaching, translation and writing. Its skills are prose with no tool or network of their own, so it runs fully local.

- Licence: MIT
- Digest: `sha256:bfbae06618205fb160da2aeb13b6473aee15e86f61ecd3b5bc5911f5288f0757`
- Blueprint: https://hanzoskills.com/blueprints/personal-1.0.0.json
- Pack listing: https://hanzoskills.com/listings/pack/personal-1.0.0.json
- Asks for: no permissions
- Skills: `edu` 1.0.0, `lang` 1.0.0, `doc` 1.0.0

## Business 1.0.0

A small-business team on top of Personal: operations, finance, sales, marketing, support and legal. The team skills direct agents to Hanzo platform tools, so it runs where those tools are: hybrid, sovereign or cloud, not local.

- Licence: MIT
- Digest: `sha256:7f099dbc36a08bc07b9cbd33f89b59a6da15c440e0c7eac263ba840c6cc780ad`
- Blueprint: https://hanzoskills.com/blueprints/business-1.0.0.json
- Pack listing: https://hanzoskills.com/listings/pack/business-1.0.0.json
- Asks for: no permissions
- Skills: `opera` 1.0.0, `fin` 1.0.0, `sal` 1.0.0, `mark` 1.0.0, `su` 1.0.0, `law` 1.0.0
