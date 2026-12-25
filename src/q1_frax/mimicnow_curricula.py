"""Generate MimicNow ``bones_categories_v1`` curricula JSON from Q1 LAFAN1 library.json.

Produces the exact schema consumed by MimicNow's World-Model-Guided Curriculum
(matching ``tools/prepare_curricula.py`` in wangyenjen/MimicNow):
  - format: "bones_categories_v1"
  - library_sha256, metadata_sha256, motion_names_sha256, motion_count
  - join_key, policy_scores_used
  - groups: [{"id", "package", "category"}, ...]
  - families: [{"id", "group_id", "content_name"}, ...]
  - clip_group_ids: [int, ...]
  - clip_family_ids: [int, ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

# Matches LAFAN1 names such as:
#   walk1_subject1, run2_subject5_M, obstacles1_subject1_span003_M, dance2_subject3
_LAFAN_RE = re.compile(
    r"^(?P<action>[a-zA-Z]+)(?P<take>\d+)?(?:_subject(?P<subject>\d+))?(?:_span\d+)?$"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_lafan_motion_name(
    name: str,
    *,
    default_package: str = "lafan1_q1",
    split_lookup: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Extract (package, category, content_name) from a LAFAN1 clip/span name.

    Mirrored clips end with ``_M``; ``content_name`` strips only the trailing ``_M``
    so original and mirrored clips map to the same curriculum family, matching
    MimicNow's ``prepare_curricula.py``.
    """
    content_name = name.removesuffix("_M")
    # Strip trailing span tag (e.g. walk1_subject1_span002 -> walk1_subject1) for source lookup
    source_clip = re.sub(r"_span\d+$", "", content_name)

    m = _LAFAN_RE.match(content_name)
    if m:
        category = m.group("action").lower()
    else:
        # Fallback: leading alphabetic token before digits/underscore
        prefix = re.split(r"[\d_]+", content_name, maxsplit=1)[0].lower()
        category = prefix or "misc"

    if split_lookup and source_clip in split_lookup:
        package = f"{default_package}_{split_lookup[source_clip]}"
    else:
        package = default_package

    return package, category, content_name


def _load_split_lookup(manifest_path: Path | None) -> tuple[dict[str, str], str]:
    """Optional frax-q1 manifest.json loader to tag train/eval splits."""
    if manifest_path is None:
        return {}, _sha256_bytes(b"no_external_manifest")
    raw = manifest_path.read_bytes()
    meta = json.loads(raw.decode("utf-8"))
    lookup: dict[str, str] = {}
    for clip in meta.get("clips", []):
        name = clip.get("source_clip") or clip.get("name")
        split = clip.get("split")
        if name and split:
            lookup[str(name)] = str(split)
    return lookup, _sha256_bytes(raw)


def build_curricula(
    library_path: Path,
    output_path: Path,
    *,
    manifest_path: Path | None = None,
    package_name: str = "lafan1_q1",
) -> dict:
    """Build MimicNow ``bones_categories_v1`` curricula JSON from library.json."""
    library_bytes = library_path.read_bytes()
    library = json.loads(library_bytes.decode("utf-8"))
    motions = library.get("motions", [])
    if not motions:
        raise ValueError(f"No motions found in {library_path}")

    split_lookup, metadata_sha256 = _load_split_lookup(manifest_path)

    group_key_to_id: dict[tuple[str, str], int] = {}
    groups: list[dict] = []

    family_key_to_id: dict[tuple[int, str], int] = {}
    families: list[dict] = []

    clip_group_ids: list[int] = []
    clip_family_ids: list[int] = []
    motion_names: list[str] = []

    for entry in motions:
        name = str(entry["name"])
        motion_names.append(name)
        pkg, category, content_name = parse_lafan_motion_name(
            name,
            default_package=package_name,
            split_lookup=split_lookup,
        )

        gkey = (pkg, category)
        if gkey not in group_key_to_id:
            gid = len(groups)
            group_key_to_id[gkey] = gid
            groups.append({"id": gid, "package": pkg, "category": category})
        gid = group_key_to_id[gkey]

        fkey = (gid, content_name)
        if fkey not in family_key_to_id:
            fid = len(families)
            family_key_to_id[fkey] = fid
            families.append({"id": fid, "group_id": gid, "content_name": content_name})
        fid = family_key_to_id[fkey]

        clip_group_ids.append(gid)
        clip_family_ids.append(fid)

    motion_names_sha256 = _sha256_bytes("\n".join(motion_names).encode("utf-8"))

    curricula = {
        "format": "bones_categories_v1",
        "library_sha256": _sha256_bytes(library_bytes),
        "metadata_sha256": metadata_sha256,
        "motion_names_sha256": motion_names_sha256,
        "motion_count": len(motions),
        "join_key": "filename (not move_name)",
        "policy_scores_used": False,
        "groups": groups,
        "families": families,
        "clip_group_ids": clip_group_ids,
        "clip_family_ids": clip_family_ids,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(curricula, indent=2) + "\n", encoding="utf-8")
    return curricula


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build MimicNow bones_categories_v1 curricula JSON for Q1 LAFAN1")
    p.add_argument("--library", type=Path, required=True, help="Path to exported library.json")
    p.add_argument("--output", type=Path, required=True, help="Output curricula JSON path")
    p.add_argument("--manifest", type=Path, default=None, help="Optional frax-q1 manifest.json for split grouping")
    p.add_argument("--package-name", default="lafan1_q1")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    curricula = build_curricula(
        args.library,
        args.output,
        manifest_path=args.manifest,
        package_name=args.package_name,
    )
    print(
        f"Built curricula ({curricula['format']}): {curricula['motion_count']} clips, "
        f"{len(curricula['groups'])} groups, {len(curricula['families'])} families -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
