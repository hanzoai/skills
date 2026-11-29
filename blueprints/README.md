# Blueprints

Signed starter workspaces, installed from one offline file. The catalog
people and apps read is `public/blueprints/index.json` (and `index.md`),
generated from the sources here by `python3 scripts/blueprints.py`.

| id | modes | needs |
| --- | --- | --- |
| `personal` | local, hybrid, cloud, self-hosted | nothing |
| `business` | hybrid, cloud, self-hosted | `personal` |

## A source

`<id>/blueprint.json` is a `hanzo.ai/blueprint/v1` WorkspaceBlueprint without
the two fields only a build knows (`files` with hashes, `source.commit`), plus
`include`: the paths it carries. `scripts/blueprints.py` refuses a skill whose
right to be redistributed is not established; see the rules at the top of
that script. Skills from phuryn/pm-skills carry `NOTICE` with them.

## Build and sign

Bundling, signing and installing are `@hanzo/skill` (`skill blueprint ...`),
the library App and Command are to call (hanzo-inc/app#563, hanzoai/desktop#66).

    python3 scripts/blueprints.py build out/
    skill blueprint pack out/personal.json --root . --out personal.bundle.json
    skill blueprint sign personal.bundle.json --key <ed25519 private key PEM> --key-id <id>

The release signing key is not in this repository and never will be. Until
Hanzo's release key and its public keyring exist, no bundle from here is
signed for customers; CI signs with a key it makes and deletes in the same
run, to prove the bundles install.

## Install, and undo

    skill blueprint plan personal.bundle.json --trust keys.json --mode local --grant files.read
    skill blueprint install personal.bundle.json --trust keys.json --mode local --grant files.read
    skill blueprint rollback personal --trust keys.json   # back one version
    skill blueprint uninstall personal                    # remove; keeps files you edited
