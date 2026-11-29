# Hanzo starter blueprints

A blueprint is a signed starter workspace in one offline file. The installer
is a library, @hanzo/skill, so an app can call it with no shell; from a
terminal it is `skill blueprint plan` then `skill blueprint install`.
Install refuses an unsigned or altered bundle, an unsupported mode, a
missing dependency and any permission you have not approved. Updates keep
files you changed; rollback and uninstall work offline.

| Blueprint | Version | Local | Hybrid | Cloud | Self-hosted | Needs |
| --- | --- | --- | --- | --- | --- | --- |
| Business (`business`) | 1.0.0 | no | yes | yes | yes | personal >=1.0.0 <2.0.0 |
| Personal (`personal`) | 1.0.0 | yes | yes | yes | yes | nothing |

## Business

A small-business team on top of Personal: operations, finance, sales, marketing, support and legal agents, with NDA, privacy-policy, SWOT, lean-canvas and value-proposition drafting. The team skills use Hanzo platform tools, so it needs hybrid, cloud or self-hosted.

License: MIT. Source: https://github.com/hanzoai/skills/tree/main/blueprints/business

Asks for:
- `files.read`: Read the contracts, numbers and notes you hand the team.
- `files.write`: Save the drafts it writes (NDAs, privacy policies, plans) as files for you to review.

Skills: `opera`, `fin`, `sal`, `mark`, `su`, `law`, `draft-nda`, `privacy-policy`, `swot-analysis`, `lean-canvas`, `value-proposition`

Notice: summarize-meeting, grammar-check, draft-nda, privacy-policy, swot-analysis, lean-canvas and value-proposition are adapted from github.com/phuryn/pm-skills at commit 9af7bfd0bc47fdad43c2eaa7a43cd13918e7aaef, MIT License, Copyright (c) 2026 Pawel Huryn. The full notice is in blueprints/NOTICE.

## Personal

A private assistant for one person: meeting notes, proofreading and tutoring. Every skill works with no account and no network, so it runs fully local.

License: MIT. Source: https://github.com/hanzoai/skills/tree/main/blueprints/personal

Asks for:
- `files.read`: Read the transcripts and documents you hand the assistant to summarise or proofread.

Skills: `summarize-meeting`, `grammar-check`, `socratic-tutor`

Notice: summarize-meeting, grammar-check, draft-nda, privacy-policy, swot-analysis, lean-canvas and value-proposition are adapted from github.com/phuryn/pm-skills at commit 9af7bfd0bc47fdad43c2eaa7a43cd13918e7aaef, MIT License, Copyright (c) 2026 Pawel Huryn. The full notice is in blueprints/NOTICE.
