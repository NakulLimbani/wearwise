"""Path resolution: CLI flag > environment/.env > YAML. No machine path is ever hard-coded."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from wearwise_nakul.data.config import ConfigError

SOURCE_TRAIN = "train2020"
SOURCE_VAL = "val2020"

ENV_NAMES = {
    "train_json": "WEARWISE_FP_TRAIN_JSON",
    "val_json": "WEARWISE_FP_VAL_JSON",
    "train_images": "WEARWISE_FP_TRAIN_IMAGES",
    "val_images": "WEARWISE_FP_VAL_IMAGES",
    "artifact_root": "WEARWISE_ARTIFACT_ROOT",
    "manifest_dir": "WEARWISE_MANIFEST_DIR",
}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_repo_root(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "packages" / "wearwise_core").is_dir():
            return cand
    return p


def load_dotenv(repo_root: Path) -> None:
    env = repo_root / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if not v:
            continue
        key = k.strip()
        if key not in os.environ:
            os.environ[key] = v
        elif os.environ[key] != v:
            logging.getLogger(__name__).warning(
                "environment variable %s=%s overrides the value in .env (%s)", key, os.environ[key], v)


@dataclass(frozen=True)
class DataPaths:
    train_json: Path | None
    val_json: Path | None
    train_images: Path | None
    val_images: Path | None
    artifact_root: Path
    manifest_dir: Path

    def require(self, *keys: str) -> None:
        missing = [k for k in keys if getattr(self, k) is None]
        if missing:
            hints = ", ".join(f"{k} (--{k.replace('_', '-')} or {ENV_NAMES[k]})" for k in missing)
            raise ConfigError(f"missing required paths: {hints}")
        for k in keys:
            p = getattr(self, k)
            if not p.exists():
                raise ConfigError(f"{k} does not exist: {p}")

    def artifact_dir(self, dataset_version: str) -> Path:
        return self.artifact_root / "data" / dataset_version


def resolve_paths(
    cfg_paths: dict[str, str | None],
    cli: dict[str, str | None],
    *,
    repo_root: Path,
    dataset_version: str,
) -> DataPaths:
    def pick(key: str) -> Path | None:
        v = cli.get(key) or os.environ.get(ENV_NAMES[key]) or cfg_paths.get(key)
        return Path(v).expanduser() if v else None

    return DataPaths(
        train_json=pick("train_json"),
        val_json=pick("val_json"),
        train_images=pick("train_images"),
        val_images=pick("val_images"),
        artifact_root=pick("artifact_root") or (repo_root / "artifacts"),
        manifest_dir=pick("manifest_dir") or (repo_root / "data_manifests" / dataset_version),
    )


class ImageIndex:
    """Resolve annotation file names under a root; tolerates nested extraction folders."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._by_name: dict[str, Path] | None = None

    def resolve(self, file_name: str) -> Path | None:
        if self.root is None:
            return None
        direct = self.root / file_name
        if direct.is_file():
            return direct
        if self._by_name is None:
            self._by_name = {
                p.name: p for p in self.root.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES
            }
        return self._by_name.get(Path(file_name).name)


class ImageResolver:
    def __init__(self, train_root: Path | None, val_root: Path | None) -> None:
        self._idx = {SOURCE_TRAIN: ImageIndex(train_root), SOURCE_VAL: ImageIndex(val_root)}

    def resolve(self, source_split: str, file_name: str) -> Path | None:
        return self._idx[source_split].resolve(file_name)

    def require(self, source_split: str, file_name: str) -> Path:
        p = self.resolve(source_split, file_name)
        if p is None:
            raise FileNotFoundError(f"image not found for {source_split}: {file_name}")
        return p