"""Build deterministic, split-safe MetaDrive runtime views.

MetaDrive 0.4.3 falls back to ``os.listdir`` when a ScenarioNet directory has
no ``dataset_summary.pkl``. That fallback is unsuitable for experiments:
filesystem order becomes the scenario-index contract, and the filename (for
example ``0.pkl``) is easily confused with the content scene identifier.

This module joins the prepared NPZ split manifest to the original pickle
scenarios by *content* ``scene_id``. It writes three small views (train, val,
test) containing deterministic summary/mapping files that point back to the
read-only raw data. Duplicate files with identical content identities and
hashes are recorded as aliases and exposed only once, preventing accidental
sample reweighting or inflated evaluation counts.

Pickle is used only because it is the on-disk ScenarioNet/MetaDrive format.
Callers must treat both the raw scenarios and generated views as trusted local
experiment inputs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from ..provenance import atomic_bytes, atomic_json, canonical_sha256, file_sha256


RUNTIME_CATALOG_SCHEMA_VERSION = 1
RUNTIME_VIEW_SCHEMA_VERSION = 1
SPLITS = ("train", "val", "test")
_SUMMARY_FILE = "dataset_summary.pkl"
_MAPPING_FILE = "dataset_mapping.pkl"
_CATALOG_FILE = "runtime_catalog.json"
_VIEW_FILE = "view_manifest.json"


def _scene_set_sha256(scene_ids: Iterable[str]) -> str:
    payload = "".join(f"{value}\n" for value in sorted(set(scene_ids)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _natural_key(path: Path) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.as_posix())
    return tuple(int(part) if part.isdigit() else part for part in parts)


def _atomic_pickle(path: Path, payload: Any) -> None:
    atomic_bytes(path, pickle.dumps(payload, protocol=4))


def _scalar_text(value: Any, *, label: str) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{label} must contain exactly one scalar value")
    text = str(array.reshape(-1)[0]).strip()
    if not text:
        raise ValueError(f"{label} must not be empty")
    return text


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


@dataclass(frozen=True)
class RuntimeScene:
    """One unique content scene in exactly one runtime split."""

    split: str
    view_index: int
    scene_id: str
    raw_key: str
    raw_relpath: str
    raw_sha256: str
    raw_aliases: tuple[str, ...]
    prepared_relpaths: tuple[str, ...]
    prepared_sha256: tuple[str, ...]
    anchor_index: int
    history_steps: int
    sdc_id: str
    adversary_id: str


def _raw_scenario_record(path: Path, raw_root: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        scenario = pickle.load(stream)
    scenario_map = _mapping(scenario, label=f"scenario {path}")
    metadata = _mapping(scenario_map.get("metadata"), label=f"metadata {path}")
    content_id = str(scenario_map.get("id", "")).strip()
    metadata_id = str(metadata.get("scenario_id", content_id)).strip()
    if not content_id or content_id != metadata_id:
        raise ValueError(
            f"raw scenario identity mismatch in {path}: id={content_id!r}, "
            f"metadata.scenario_id={metadata_id!r}"
        )
    sdc_id = str(metadata.get("sdc_id", "")).strip()
    if not sdc_id:
        raise ValueError(f"raw scenario {path} has no metadata.sdc_id")
    objects = [str(value) for value in metadata.get("objects_of_interest", ())]
    adversaries = [value for value in objects if value != sdc_id]
    if len(adversaries) != 1:
        raise ValueError(
            f"raw scenario {path} must have exactly one non-SDC object_of_interest"
        )
    anchor = int(metadata.get("current_time_index", -1))
    tracks = _mapping(scenario_map.get("tracks"), label=f"tracks {path}")
    if sdc_id not in tracks or adversaries[0] not in tracks:
        raise ValueError(f"raw scenario {path} is missing its SDC or adversary track")
    if anchor < 0:
        raise ValueError(f"raw scenario {path} has invalid current_time_index={anchor}")
    relative = path.relative_to(raw_root).as_posix()
    return {
        "scene_id": content_id,
        "raw_relpath": relative,
        "raw_key": path.name,
        "raw_sha256": file_sha256(path),
        "anchor_index": anchor,
        "sdc_id": sdc_id,
        "adversary_id": adversaries[0],
    }


def _prepared_records(
    manifest: Mapping[str, Any],
    manifest_path: Path,
    *,
    verify_hashes: bool,
) -> tuple[Path, dict[str, dict[str, Any]], dict[str, str]]:
    root_value = manifest.get("root")
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("split manifest requires a non-empty root")
    prepared_root = Path(root_value).expanduser()
    if not prepared_root.is_absolute():
        prepared_root = manifest_path.parent / prepared_root
    prepared_root = prepared_root.resolve(strict=True)
    split_values = _mapping(manifest.get("splits"), label="manifest.splits")
    group_values = _mapping(manifest.get("groups"), label="manifest.groups")
    expected_hashes = _mapping(manifest.get("sha256"), label="manifest.sha256")

    owners: dict[str, str] = {}
    for split in SPLITS:
        groups = group_values.get(split)
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"manifest.groups.{split} must be a non-empty list")
        for value in groups:
            scene_id = str(value)
            previous = owners.setdefault(scene_id, split)
            if previous != split:
                raise ValueError(
                    f"scene {scene_id!r} is assigned to both {previous} and {split}"
                )

    records: dict[str, dict[str, Any]] = {}
    seen_relpaths: set[str] = set()
    for split in SPLITS:
        values = split_values.get(split)
        if not isinstance(values, list) or not values:
            raise ValueError(f"manifest.splits.{split} must be a non-empty list")
        for value in values:
            relative = str(value)
            if relative in seen_relpaths:
                raise ValueError(f"prepared file appears more than once: {relative}")
            seen_relpaths.add(relative)
            path = (prepared_root / relative).resolve(strict=True)
            if prepared_root not in path.parents:
                raise ValueError(f"prepared path escapes manifest root: {relative}")
            digest = file_sha256(path)
            expected = expected_hashes.get(relative, expected_hashes.get(path.name))
            if verify_hashes and digest != expected:
                raise ValueError(f"prepared dataset hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as data:
                if "scene_id" not in data.files or "adversary_id" not in data.files:
                    raise ValueError(f"prepared sample lacks identity fields: {path}")
                scene_id = _scalar_text(data["scene_id"], label=f"scene_id in {path}")
                adversary_id = _scalar_text(
                    data["adversary_id"], label=f"adversary_id in {path}"
                )
                if "ego_history" not in data.files:
                    raise ValueError(f"prepared sample lacks ego_history: {path}")
                history = np.asarray(data["ego_history"])
                if history.ndim != 2 or history.shape[0] < 1:
                    raise ValueError(f"invalid ego_history in {path}: {history.shape}")
                history_steps = int(history.shape[0])
            if owners.get(scene_id) != split:
                raise ValueError(
                    f"prepared scene {scene_id!r} is in split {split} but group owner is "
                    f"{owners.get(scene_id)!r}"
                )
            record = records.setdefault(
                scene_id,
                {
                    "split": split,
                    "adversary_id": adversary_id,
                    "history_steps": history_steps,
                    "prepared_relpaths": [],
                    "prepared_sha256": [],
                },
            )
            if (
                record["split"] != split
                or record["adversary_id"] != adversary_id
                or record["history_steps"] != history_steps
            ):
                raise ValueError(f"inconsistent duplicate prepared scene: {scene_id}")
            record["prepared_relpaths"].append(relative)
            record["prepared_sha256"].append(digest)

    if set(records) != set(owners):
        missing = sorted(set(owners).difference(records))
        extra = sorted(set(records).difference(owners))
        raise ValueError(
            f"manifest group/sample identities disagree: missing={missing[:3]}, "
            f"extra={extra[:3]}"
        )
    return prepared_root, records, owners


def _scan_raw(raw_root: Path) -> dict[str, list[dict[str, Any]]]:
    paths = sorted(
        (
            path
            for path in raw_root.rglob("*.pkl")
            if path.name not in {_SUMMARY_FILE, _MAPPING_FILE}
        ),
        key=lambda path: _natural_key(path.relative_to(raw_root)),
    )
    if not paths:
        raise ValueError(f"no raw scenario pickle files found in {raw_root}")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        record = _raw_scenario_record(path, raw_root)
        grouped[str(record["scene_id"])].append(record)
    return grouped


def _build_scene_records(
    raw_root: Path,
    prepared_records: Mapping[str, Mapping[str, Any]],
) -> list[RuntimeScene]:
    raw_records = _scan_raw(raw_root)
    if set(raw_records) != set(prepared_records):
        missing = sorted(set(prepared_records).difference(raw_records))
        extra = sorted(set(raw_records).difference(prepared_records))
        raise ValueError(
            "raw/prepared content identities disagree: "
            f"missing_raw={missing[:3]}, unreferenced_raw={extra[:3]}"
        )

    by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for scene_id, prepared in prepared_records.items():
        candidates = sorted(
            raw_records[scene_id], key=lambda value: _natural_key(Path(value["raw_relpath"]))
        )
        hashes = {str(value["raw_sha256"]) for value in candidates}
        if len(hashes) != 1:
            raise ValueError(
                f"duplicate raw scene_id {scene_id!r} has non-identical file hashes"
            )
        canonical = candidates[0]
        if canonical["adversary_id"] != prepared["adversary_id"]:
            raise ValueError(
                f"raw/prepared adversary mismatch for {scene_id}: "
                f"{canonical['adversary_id']} != {prepared['adversary_id']}"
            )
        history_steps = int(prepared["history_steps"])
        anchor = int(canonical["anchor_index"])
        if anchor + 1 < history_steps:
            raise ValueError(
                f"scene {scene_id} anchor {anchor} cannot provide {history_steps} history steps"
            )
        by_split[str(prepared["split"])].append(
            {
                "scene_id": scene_id,
                "canonical": canonical,
                "aliases": tuple(value["raw_relpath"] for value in candidates[1:]),
                "prepared": prepared,
            }
        )

    scenes: list[RuntimeScene] = []
    for split in SPLITS:
        ordered = sorted(
            by_split[split],
            key=lambda value: (value["scene_id"], value["canonical"]["raw_relpath"]),
        )
        keys = [str(value["canonical"]["raw_key"]) for value in ordered]
        if len(keys) != len(set(keys)):
            raise ValueError(
                f"split {split} has duplicate raw basenames; flattening into a MetaDrive "
                "summary would be ambiguous"
            )
        for index, value in enumerate(ordered):
            canonical = value["canonical"]
            prepared = value["prepared"]
            scenes.append(
                RuntimeScene(
                    split=split,
                    view_index=index,
                    scene_id=str(value["scene_id"]),
                    raw_key=str(canonical["raw_key"]),
                    raw_relpath=str(canonical["raw_relpath"]),
                    raw_sha256=str(canonical["raw_sha256"]),
                    raw_aliases=tuple(str(item) for item in value["aliases"]),
                    prepared_relpaths=tuple(
                        str(item) for item in prepared["prepared_relpaths"]
                    ),
                    prepared_sha256=tuple(
                        str(item) for item in prepared["prepared_sha256"]
                    ),
                    anchor_index=int(canonical["anchor_index"]),
                    history_steps=int(prepared["history_steps"]),
                    sdc_id=str(canonical["sdc_id"]),
                    adversary_id=str(canonical["adversary_id"]),
                )
            )
    return scenes


def _catalog_payload(
    *,
    raw_root: Path,
    prepared_root: Path,
    split_manifest: Path,
    output_root: Path,
    scenes: Sequence[RuntimeScene],
) -> dict[str, Any]:
    split_scene_ids = {
        split: [scene.scene_id for scene in scenes if scene.split == split]
        for split in SPLITS
    }
    sets = {split: set(values) for split, values in split_scene_ids.items()}
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            if sets[left] & sets[right]:
                raise ValueError("runtime train/val/test content identities are not disjoint")
    payload: dict[str, Any] = {
        "schema_version": RUNTIME_CATALOG_SCHEMA_VERSION,
        "raw_root": os.path.relpath(raw_root, output_root),
        "prepared_root": os.path.relpath(prepared_root, output_root),
        "source_split_manifest": os.path.relpath(split_manifest, output_root),
        "source_split_manifest_sha256": file_sha256(split_manifest),
        "deduplication_identity": "content_scene_id_plus_raw_sha256",
        "ordering": "content_scene_id_then_raw_relpath",
        "split_counts": {split: len(split_scene_ids[split]) for split in SPLITS},
        "split_scene_id_set_sha256": {
            split: _scene_set_sha256(split_scene_ids[split]) for split in SPLITS
        },
        "pairwise_disjoint": True,
        "entries": [asdict(scene) for scene in scenes],
    }
    payload["catalog_sha256"] = canonical_sha256(payload)
    return payload


def _write_view(
    output_root: Path,
    raw_root: Path,
    catalog: Mapping[str, Any],
    split: str,
) -> dict[str, Any]:
    view_directory = output_root / split
    view_directory.mkdir(parents=True, exist_ok=True)
    entries = [entry for entry in catalog["entries"] if entry["split"] == split]
    entries.sort(key=lambda entry: int(entry["view_index"]))
    if [int(entry["view_index"]) for entry in entries] != list(range(len(entries))):
        raise ValueError(f"runtime split {split} does not have dense view indices")

    summary: dict[str, dict[str, Any]] = {}
    mapping: dict[str, str] = {}
    for entry in entries:
        raw_path = raw_root / str(entry["raw_relpath"])
        raw_key = str(entry["raw_key"])
        if raw_path.name != raw_key:
            raise ValueError(f"runtime raw key/path mismatch: {entry}")
        summary[raw_key] = {
            "scenario_id": str(entry["scene_id"]),
            "current_time_index": int(entry["anchor_index"]),
            "raw_sha256": str(entry["raw_sha256"]),
        }
        mapping[raw_key] = os.path.relpath(raw_path.parent, view_directory)

    summary_path = view_directory / _SUMMARY_FILE
    mapping_path = view_directory / _MAPPING_FILE
    _atomic_pickle(summary_path, summary)
    _atomic_pickle(mapping_path, mapping)
    view_payload: dict[str, Any] = {
        "schema_version": RUNTIME_VIEW_SCHEMA_VERSION,
        "split": split,
        "role": {"train": "ppo_training", "val": "kill_gate", "test": "main_evaluation"}[
            split
        ],
        "count_unique": len(entries),
        "count_prepared_files": sum(len(entry["prepared_relpaths"]) for entry in entries),
        "scene_id_set_sha256": str(catalog["split_scene_id_set_sha256"][split]),
        "catalog_sha256": str(catalog["catalog_sha256"]),
        "source_split_manifest_sha256": str(catalog["source_split_manifest_sha256"]),
        "dataset_summary_sha256": file_sha256(summary_path),
        "dataset_mapping_sha256": file_sha256(mapping_path),
        "entries": entries,
    }
    view_payload["view_manifest_sha256"] = canonical_sha256(view_payload)
    atomic_json(view_directory / _VIEW_FILE, view_payload)
    return view_payload


def build_runtime_views(
    raw_directory: str | Path,
    split_manifest: str | Path,
    output_directory: str | Path,
    *,
    verify_prepared_hashes: bool = True,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Build deterministic train/val/test MetaDrive views and return the catalog.

    Existing output is accepted only after full manifest and file validation;
    the function never silently overwrites an experiment index.
    """

    raw_root = Path(raw_directory).expanduser().resolve(strict=True)
    manifest_path = Path(split_manifest).expanduser().resolve(strict=True)
    output_root = Path(output_directory).expanduser().resolve()
    existing = output_root / _CATALOG_FILE
    if existing.exists():
        if not reuse_existing:
            raise FileExistsError(f"runtime catalog already exists: {existing}")
        catalog = json.loads(existing.read_text(encoding="utf-8"))
        if not isinstance(catalog, dict):
            raise ValueError(f"runtime catalog must be a mapping: {existing}")
        catalog_digest = str(catalog.get("catalog_sha256", ""))
        unhashed_catalog = dict(catalog)
        unhashed_catalog.pop("catalog_sha256", None)
        if catalog_digest != canonical_sha256(unhashed_catalog):
            raise ValueError(f"runtime catalog logical hash mismatch: {existing}")
        if str(catalog.get("source_split_manifest_sha256")) != file_sha256(manifest_path):
            raise ValueError("existing runtime catalog was built from a different split manifest")
        configured_raw = (output_root / str(catalog.get("raw_root", ""))).resolve()
        if configured_raw != raw_root:
            raise ValueError("existing runtime catalog points to a different raw directory")
        for split in SPLITS:
            load_runtime_view(output_root / split, expected_split=split, verify_files=True)
        return catalog

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"refusing to populate non-empty runtime output directory: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("split manifest must be a JSON mapping")
    prepared_root, prepared, _ = _prepared_records(
        manifest, manifest_path, verify_hashes=verify_prepared_hashes
    )
    scenes = _build_scene_records(raw_root, prepared)
    catalog = _catalog_payload(
        raw_root=raw_root,
        prepared_root=prepared_root,
        split_manifest=manifest_path,
        output_root=output_root,
        scenes=scenes,
    )
    atomic_json(output_root / _CATALOG_FILE, catalog)
    for split in SPLITS:
        _write_view(output_root, raw_root, catalog, split)
    return catalog


def load_runtime_view(
    view_directory: str | Path,
    *,
    expected_split: str | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Load and validate one generated MetaDrive view manifest."""

    directory = Path(view_directory).expanduser().resolve(strict=True)
    path = directory / _VIEW_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"unsupported runtime view manifest: {path}")
    digest = str(payload.get("view_manifest_sha256", ""))
    unhashed = dict(payload)
    unhashed.pop("view_manifest_sha256", None)
    if digest != canonical_sha256(unhashed):
        raise ValueError(f"runtime view manifest hash mismatch: {path}")
    split = str(payload.get("split", ""))
    if split not in SPLITS or (expected_split is not None and split != expected_split):
        raise ValueError(f"runtime view split mismatch: expected {expected_split}, got {split}")
    entries = payload.get("entries")
    if not isinstance(entries, list) or len(entries) != int(payload.get("count_unique", -1)):
        raise ValueError(f"runtime view entry count mismatch: {path}")
    indices = [int(entry["view_index"]) for entry in entries]
    if indices != list(range(len(entries))):
        raise ValueError(f"runtime view indices are not dense and ordered: {path}")
    scene_ids = [str(entry["scene_id"]) for entry in entries]
    if len(scene_ids) != len(set(scene_ids)):
        raise ValueError(f"runtime view contains duplicate scene IDs: {path}")
    if _scene_set_sha256(scene_ids) != payload.get("scene_id_set_sha256"):
        raise ValueError(f"runtime scene-ID set hash mismatch: {path}")
    if verify_files:
        catalog_path = directory.parent / _CATALOG_FILE
        catalog_root: Path | None = None
        if catalog_path.is_file():
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            if not isinstance(catalog, dict):
                raise ValueError(f"runtime catalog must be a mapping: {catalog_path}")
            catalog_digest = str(catalog.get("catalog_sha256", ""))
            unhashed_catalog = dict(catalog)
            unhashed_catalog.pop("catalog_sha256", None)
            if catalog_digest != canonical_sha256(unhashed_catalog):
                raise ValueError(f"runtime catalog logical hash mismatch: {catalog_path}")
            if catalog_digest != payload.get("catalog_sha256"):
                raise ValueError("runtime view/catalog identity mismatch")
            catalog_root = (
                directory.parent / str(catalog.get("raw_root", ""))
            ).resolve(strict=True)
        summary_path = directory / _SUMMARY_FILE
        mapping_path = directory / _MAPPING_FILE
        if file_sha256(summary_path) != payload.get("dataset_summary_sha256"):
            raise ValueError(f"MetaDrive summary hash mismatch: {summary_path}")
        if file_sha256(mapping_path) != payload.get("dataset_mapping_sha256"):
            raise ValueError(f"MetaDrive mapping hash mismatch: {mapping_path}")
        with summary_path.open("rb") as stream:
            summary = pickle.load(stream)
        with mapping_path.open("rb") as stream:
            mapping = pickle.load(stream)
        expected_keys = [str(entry["raw_key"]) for entry in entries]
        if list(summary) != expected_keys or list(mapping) != expected_keys:
            raise ValueError("MetaDrive summary/mapping order does not match view indices")
        for entry in entries:
            raw_key = str(entry["raw_key"])
            resolved = (directory / str(mapping[raw_key]) / raw_key).resolve(strict=True)
            if catalog_root is not None:
                expected_raw = (
                    catalog_root / str(entry["raw_relpath"])
                ).resolve(strict=True)
                if resolved != expected_raw or not (
                    resolved == catalog_root or catalog_root in resolved.parents
                ):
                    raise ValueError(f"runtime mapping escapes declared raw root: {resolved}")
            if file_sha256(resolved) != str(entry["raw_sha256"]):
                raise ValueError(f"raw scenario hash mismatch: {resolved}")
    return payload


def assert_scene_sets_disjoint(*views: Mapping[str, Any]) -> None:
    """Raise when any supplied runtime views share a content scene identity."""

    seen: dict[str, str] = {}
    for view in views:
        split = str(view.get("split", "unknown"))
        for entry in view.get("entries", ()):
            scene_id = str(entry["scene_id"])
            if scene_id in seen:
                raise ValueError(
                    f"scene leakage between runtime views {seen[scene_id]} and {split}: "
                    f"{scene_id}"
                )
            seen[scene_id] = split


__all__ = [
    "RUNTIME_CATALOG_SCHEMA_VERSION",
    "RUNTIME_VIEW_SCHEMA_VERSION",
    "RuntimeScene",
    "SPLITS",
    "assert_scene_sets_disjoint",
    "build_runtime_views",
    "load_runtime_view",
]
