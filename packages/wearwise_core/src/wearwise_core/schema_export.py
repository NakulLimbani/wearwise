"""Generate/check JSON-schema snapshots: python -m wearwise_core.schema_export [--check] --out contracts/schemas"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wearwise_core.attributes import AttributePrediction
from wearwise_core.duplicates import DuplicateCandidateSet
from wearwise_core.embeddings import EmbeddingRecord
from wearwise_core.errors import PipelineErrorInfo
from wearwise_core.garment import SegmentationResult
from wearwise_core.image import FaceDetectionResult, ImageInput, PrivacyStageResult
from wearwise_core.interfaces import ComponentAvailability
from wearwise_core.outfits import Outfit, WearEvent
from wearwise_core.review import DuplicateDecision, ProposalReviewDecision

MODELS = (
    ImageInput,
    FaceDetectionResult,
    PrivacyStageResult,
    SegmentationResult,
    AttributePrediction,
    EmbeddingRecord,
    DuplicateCandidateSet,
    ProposalReviewDecision,
    DuplicateDecision,
    Outfit,
    WearEvent,
    PipelineErrorInfo,
    ComponentAvailability,
)

MODEL_BY_NAME = {m.__name__: m for m in MODELS}


def schema_text(model: type) -> str:
    return json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"


def export_all(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for m in MODELS:
        p = out_dir / f"{m.__name__}.schema.json"
        p.write_text(schema_text(m), encoding="utf-8", newline="\n")
        written.append(p)
    return written


def check_all(out_dir: Path) -> list[str]:
    problems = []
    for m in MODELS:
        p = out_dir / f"{m.__name__}.schema.json"
        if not p.is_file():
            problems.append(f"missing snapshot: {p}")
        elif p.read_text(encoding="utf-8").replace("\r\n", "\n") != schema_text(m):
            problems.append(f"snapshot out of date: {p}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("contracts/schemas"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        problems = check_all(args.out)
        for p in problems:
            print(p, file=sys.stderr)
        if problems:
            print("Contract changed or snapshots missing. If intentional: regenerate and commit.", file=sys.stderr)
        return 1 if problems else 0
    for p in export_all(args.out):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())