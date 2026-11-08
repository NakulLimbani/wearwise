# Contributing

## Branches
`main` (protected) <- `integration` <- `nakul/<topic>`, `malhar/<topic>` (short-lived).
Never force-push shared branches. Rebase your own feature branch; merge into `integration` by PR.

## Ownership
- Edit only your own `members/<you>/` and the apps you own (see `.github/CODEOWNERS`).
- `packages/wearwise_core`, `contracts/`, `data_manifests/`, `docs/decisions/` need the other member's review.
- Never import `wearwise_nakul` from Malhar's code or the reverse. Cross-member use goes through
  `wearwise_core` protocols and serialized contract payloads.

## Contract changes
1. Separate PR from any model work. 2. Prefer additive, optional fields. 3. Breaking change = bump
major in `SCHEMA_VERSION` and add a migration note in `contracts/README.md`.
4. Regenerate snapshots: `python -m wearwise_core.schema_export --out contracts/schemas`.

## Hygiene
No datasets, private photos, weights, `.env`, or run outputs in Git. Manifests and configs are tracked.
Namespaced outputs: `artifacts/<area>/<owner>/<model>/<run_id>/`. Before PR: ruff, your tests, core tests.