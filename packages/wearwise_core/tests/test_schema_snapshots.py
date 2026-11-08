from pathlib import Path

from wearwise_core.schema_export import check_all

REPO = Path(__file__).resolve().parents[3]


def test_snapshots_up_to_date():
    problems = check_all(REPO / "contracts" / "schemas")
    assert not problems, "\n".join(problems) + (
        "\nRun: python -m wearwise_core.schema_export --out contracts/schemas (and commit)"
    )