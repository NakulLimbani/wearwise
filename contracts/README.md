# Contracts

`schemas/*.schema.json` are generated snapshots of the Pydantic contracts in `packages/wearwise_core`.
`examples/*.example.json` are **FIXTURES** (invented values, not model output) validated in CI.

Regenerate after an intentional contract change (and commit the diff in its own PR):
`python -m wearwise_core.schema_export --out contracts/schemas`

Versioning: `SCHEMA_VERSION` major = compatibility. Additive optional fields stay in the same major;
removals/renames/semantic changes bump the major and add a migration note below.

## Changelog
- 1.0.0 initial contracts.