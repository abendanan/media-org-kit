#!/usr/bin/env python3
"""
File: build_people_index.py

Part of the scripts_album toolkit. Run with --version to print the current
version; see CHANGELOG.md in the repository root for release history.

Prerequisite — Run init_env.sh first:
  Before running this script, run `init_env.sh` so that system tools
  (`ffmpeg`, `exiftool`, build tools for dlib) and the virtual environment
  at `~/venvs/photo-organizer` are set up with `face_recognition`,
  `scikit-learn`, and everything else this toolkit needs.

How It Works:
- Caches face boxes and 128-d encodings on disk (face_cache.pkl) keyed by
  photo path, file size, and mtime_ns so repeated runs only process new or
  modified photos.
- Groups similar face encodings into clusters (cluster_000, cluster_001, ...)
  using DBSCAN while marking isolated/ambiguous faces as unclustered (-1).
- Auto-generates and updates people_names.json so you can map cluster IDs to
  real names once and reuse them across future runs.
- Creates hard links inside by_person/<Label>/ pointing to organized photos
  (avoiding large file copies, and unlike symlinks, visible as normal files
  in Windows Explorer/Photos) and writes cluster_samples.csv and
  people_index.csv.

How to Run It Safely:
1. Ensure organize_media.py has already organized photos into your --organized-dir
   (YYYY-MM folders).
2. Activate your venv in your current Ubuntu/WSL shell and verify it is active:
       source ~/venvs/photo-organizer/bin/activate
       echo "$VIRTUAL_ENV"
       cd /path/to/scripts_album
3. Run a dry run first:
       python build_people_index.py --organized-dir /path/to/organized
4. Apply changes once ready:
       python build_people_index.py --apply --organized-dir /path/to/organized

How You Will Name People Once Clustered:
1. Run `python build_people_index.py --apply` after `organize_media.py --apply`.
2. Open <organized-dir>/cluster_samples.csv (or people_names.json) to see
   which photos belong to each cluster_000, cluster_001, etc.
3. Edit people_names.json to map cluster IDs to real names (for example,
   "cluster_000": "Juliette"), then run `python build_people_index.py --apply`
   again—it reuses face_cache.pkl without re-encoding all photos and
   reorganizes by_person/ under the real names.

Outputs in OUTPUT_DIR:
- face_cache.pkl         : Cached face boxes and 128-d encodings per photo
- cluster_centroids.json : Mean encoding per cluster ID from the last --apply
                           run, used to keep cluster IDs stable across runs
                           (see note below)
- people_names.json      : Map cluster IDs (e.g. "cluster_000") -> real names
- cluster_samples.csv    : Summary & sample photos per cluster to help name them
- people_index.csv       : Flat index of matched photos, cluster/person, dates
- by_person/<Label>/     : Hard links to organized photos (no large file copies;
                           shows as normal files in Windows Explorer/Photos)

Note on Cluster ID Stability:
- DBSCAN re-clusters the full set of cached encodings (old + new photos) on
  every run, so its raw integer labels are not inherently stable: adding new
  photos can shift which numeric label a given person gets.
- To keep `people_names.json` mappings correct across runs, each run's new
  cluster centroids are matched against the previous run's centroids
  (nearest-neighbor under CLUSTER_MATCH_MAX_DIST); a matching cluster keeps
  its prior cluster_NNN ID, and only genuinely new clusters get a fresh ID.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import re
import shutil
import stat
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.cluster import DBSCAN

from config import VERSION, ToolkitConfig, load_config

# face_recognition (dlib) is only needed by extract_faces_for_photo's actual
# detection/encoding call, so it's imported lazily there instead of here.
# That keeps the rest of this module -- link/manifest safety, cluster-ID
# bookkeeping, reconciliation, etc. -- importable and testable (with the real
# detector monkeypatched out) in environments that skip dlib's multi-minute
# compile, such as CI.

# Register HEIC/HEIF decoding with Pillow (iPhone default photo format);
# face_recognition.load_image_file() opens images via Pillow internally, so
# this is enough to make HEIC photos clusterable too.
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".heic", ".heif"}
SKIP_DIR_NAMES = {
    "by_person",
    "_quarantine",
    "_duplicates_whatsapp",
    "_blur_review",
    "_review_sheets",
    "_audit_history",
    "_face_review",
    "__pycache__",
}

FACE_REVIEW_DIR_NAME = "_face_review"
FACE_REVIEW_MAX_FACES_PER_SHEET = 5   # Representative crops shown per named/numbered cluster
FACE_REVIEW_MAX_UNCLUSTERED = 25      # Cap on the single "unclustered faces" sheet
FACE_REVIEW_CROP_SIZE = (180, 180)

CACHE_SAVE_EVERY = 50      # Flush face_cache.pkl every N newly-encoded photos (crash safety)
MANIFEST_FILENAME = "by_person_manifest.json"  # Tool-owned by_person/ link paths, for safe cleanup
FACE_REVIEW_MANIFEST_FILENAME = "_face_review_manifest.json"  # Generated sheet names and content digests


@dataclass
class FaceEntry:
    photo_path: str
    face_index: int
    top: int
    right: int
    bottom: int
    left: int
    encoding: list[float]


def iter_organized_photos(root_dir: Path) -> list[Path]:
    photos: list[Path] = []
    if not root_dir.exists():
        return photos

    for p in sorted(root_dir.rglob("*")):
        # Check is_symlink() before is_file() so symlinks under by_person/ are never scanned
        if p.is_symlink() or not p.is_file():
            continue
        if {part.lower() for part in p.parts} & SKIP_DIR_NAMES:
            continue
        if p.suffix.lower() in PHOTO_EXTS:
            photos.append(p)
    return photos


def load_cache(cache_path: Path) -> dict[str, dict]:
    """Load face_cache.pkl. `pickle.load` executes arbitrary code for
    whatever object graph the file encodes, so this is only safe because
    `cache_path` lives inside --organized-dir, a location the user already
    controls -- it is NOT validated or sandboxed against a maliciously
    crafted file. If something else writes to that directory (a shared
    machine, a compromised dependency, a restored backup of unknown
    provenance), treat the archive as untrusted and don't run this tool
    against it unchecked. A corrupt or unexpected (non-dict) payload is
    treated as a cold cache rather than raised, but that is not a security
    boundary -- it only covers accidental corruption, not a crafted file.
    """
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("rb") as f:
            data = pickle.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _refuse_symlink(path: Path) -> None:
    """Refuse to open `path` for writing if it is already a symlink.

    open(path, "w"/"wb") follows a pre-existing symlink and writes through
    it to whatever it points at -- a leftover/planted file at a well-known
    output filename could otherwise redirect a write to clobber an
    arbitrary file outside the archive. Applies to every atomic-write
    ".tmp" staging file in this module.
    """
    if path.is_symlink():
        raise ValueError(f"Refusing to write through a pre-existing symlink: {path}")


def save_cache(cache_path: Path, cache_data: dict[str, dict]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + ".tmp")
    _refuse_symlink(tmp_path)
    with tmp_path.open("wb") as f:
        pickle.dump(cache_data, f)
    tmp_path.replace(cache_path)


def _cache_fingerprint(photo: Path, detection_model: str) -> str:
    st = photo.stat()
    # Including the detection model means switching --detection-model (e.g.
    # hog -> cnn) correctly invalidates cached encodings instead of silently
    # reusing results produced by a different detector.
    return f"{st.st_size}:{st.st_mtime_ns}:{detection_model}"


def extract_faces_for_photo(photo_path: Path, model: str = "hog") -> list[FaceEntry]:
    import face_recognition

    image = face_recognition.load_image_file(str(photo_path))
    locations = face_recognition.face_locations(image, model=model)
    encodings = face_recognition.face_encodings(image, known_face_locations=locations)

    entries: list[FaceEntry] = []
    for idx, ((top, right, bottom, left), enc) in enumerate(zip(locations, encodings)):
        entries.append(
            FaceEntry(
                photo_path=str(photo_path),
                face_index=idx,
                top=int(top),
                right=int(right),
                bottom=int(bottom),
                left=int(left),
                encoding=[float(x) for x in enc],
            )
        )
    return entries


def _atomic_write_json(path: Path, data: object, **dump_kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    _refuse_symlink(tmp_path)
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, **dump_kwargs)
    tmp_path.replace(path)


def load_manifest(path: Path) -> set[str]:
    """Load the set of by_person/ link paths this tool created/verified on
    the previous run, so stale ones (renamed cluster, removed photo, etc.)
    can be safely identified and removed without risking deleting a file
    this tool doesn't actually own."""
    if not path.exists():
        return set()
    try:
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            return {str(p) for p in loaded}
    except Exception:
        pass
    return set()


def save_manifest(path: Path, link_paths: set[str]) -> None:
    _atomic_write_json(path, sorted(link_paths))


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    _refuse_symlink(tmp_path)
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def _backup_corrupt_file(path: Path, dry_run: bool) -> bool:
    """Preserve an unparseable JSON file instead of silently discarding it.

    people_names.json and cluster_centroids.json can hold manually-entered
    naming work that took real effort to build; losing it with no trace on a
    parse failure is worse than a loud warning + a recoverable backup copy.
    Skipped in dry_run -- a preview run must not have the real side effect
    of writing a backup file to disk.

    Returns whether it is now safe to overwrite `path` with a fresh rebuilt
    version: True in dry_run (nothing is actually written this run anyway),
    or if the backup copy was actually written; False if the backup itself
    failed, in which case the caller must leave `path` untouched rather than
    discard the only remaining copy of its (possibly unrecoverable) content.
    """
    if dry_run:
        print(f"[DRY-RUN] {path} is corrupt/unreadable; would back it up and start fresh.")
        return True
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.name}.corrupt-{stamp}")
    try:
        shutil.copyfile(path, backup_path)
        print(f"[WARN] {path} is corrupt/unreadable; backed up to {backup_path} and starting fresh.")
        return True
    except OSError as exc:
        print(
            f"[WARN] {path} is corrupt/unreadable, and backing it up also failed ({exc}). "
            f"Leaving it untouched on disk and skipping this run's update to it."
        )
        return False


def load_or_update_names_map(
    names_path: Path, cluster_ids: list[str], dry_run: bool
) -> dict[str, str]:
    names_map: dict[str, str] = {}
    safe_to_write = True
    if names_path.exists():
        try:
            with names_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    names_map = {str(k): str(v) for k, v in loaded.items()}
                else:
                    raise ValueError("people_names.json must contain a JSON object")
        except Exception:
            safe_to_write = _backup_corrupt_file(names_path, dry_run)
            names_map = {}

    changed = False
    for cid in sorted(set(cluster_ids)):
        if cid not in names_map:
            names_map[cid] = ""
            changed = True

    if changed and not dry_run and safe_to_write:
        _atomic_write_json(names_path, names_map, indent=2, ensure_ascii=False)

    return names_map


def load_centroids(path: Path, dry_run: bool = False) -> tuple[dict[str, list[float]], bool]:
    """Returns (centroids, safe_to_overwrite) -- see `_backup_corrupt_file`."""
    if not path.exists():
        return {}, True
    try:
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                return {str(k): [float(x) for x in v] for k, v in loaded.items()}, True
            raise ValueError("cluster_centroids.json must contain a JSON object")
    except Exception:
        safe_to_write = _backup_corrupt_file(path, dry_run)
    return {}, safe_to_write


def _existing_names_map_keys(names_path: Path) -> set[str]:
    """Best-effort peek at people_names.json's existing cluster IDs, without
    triggering a corrupt-file backup (the real load a few lines later already
    handles that) -- used so a fresh/reused cluster ID is never allocated
    from a surviving people_names.json even if cluster_centroids.json was
    just reset after being found corrupt."""
    if not names_path.exists():
        return set()
    try:
        with names_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            return set(loaded.keys())
    except Exception:
        pass
    return set()


def save_centroids(path: Path, centroids: dict[str, list[float]]) -> None:
    _atomic_write_json(path, centroids, indent=2)


def _next_cluster_id(existing_ids: set[str]) -> str:
    max_n = -1
    for cid in existing_ids:
        if cid.startswith("cluster_"):
            try:
                max_n = max(max_n, int(cid.split("_", 1)[1]))
            except ValueError:
                continue
    return f"cluster_{max_n + 1:03d}"


def assign_stable_cluster_ids(
    raw_labels: np.ndarray,
    vectors: np.ndarray,
    previous_centroids: dict[str, list[float]],
    max_match_dist: float,
    reserved_ids: frozenset[str] = frozenset(),
) -> tuple[list[str], dict[str, list[float]]]:
    """
    Map DBSCAN's per-run integer labels onto stable cluster_NNN IDs.

    DBSCAN re-clusters the full (old + new) encoding set every run, so its raw
    labels can shift whenever photos are added. To keep people_names.json
    mappings valid, each new cluster's centroid is matched (nearest-neighbor,
    greedy) against the previous run's centroids; a close-enough match reuses
    the prior ID, and only unmatched (genuinely new) clusters get a fresh one.

    `reserved_ids` (normally people_names.json's existing keys) is never
    reused for a fresh ID even if it's absent from `previous_centroids` --
    otherwise a reset/corrupted cluster_centroids.json (which no longer
    blocks reuse of an ID) could let a brand-new, different cluster be
    allocated an ID that still has someone's name attached to it in
    people_names.json.
    """
    unique_raw = sorted({int(lbl) for lbl in raw_labels if int(lbl) != -1})
    new_centroids: dict[int, np.ndarray] = {
        raw: vectors[raw_labels == raw].mean(axis=0) for raw in unique_raw
    }

    candidate_pairs: list[tuple[float, int, str]] = []
    for raw, centroid in new_centroids.items():
        for cid, prev_vec in previous_centroids.items():
            dist = float(np.linalg.norm(centroid - np.array(prev_vec, dtype=np.float64)))
            if dist <= max_match_dist:
                candidate_pairs.append((dist, raw, cid))
    candidate_pairs.sort(key=lambda item: item[0])

    raw_to_cid: dict[int, str] = {}
    used_cids: set[str] = set()
    for dist, raw, cid in candidate_pairs:
        if raw in raw_to_cid or cid in used_cids:
            continue
        raw_to_cid[raw] = cid
        used_cids.add(cid)

    known_ids = set(previous_centroids.keys()) | set(raw_to_cid.values()) | set(reserved_ids)
    for raw in unique_raw:
        if raw not in raw_to_cid:
            new_id = _next_cluster_id(known_ids)
            raw_to_cid[raw] = new_id
            known_ids.add(new_id)

    updated_centroids = dict(previous_centroids)
    for raw, cid in raw_to_cid.items():
        updated_centroids[cid] = new_centroids[raw].tolist()

    cluster_ids = [
        "unclustered" if int(lbl) == -1 else raw_to_cid[int(lbl)] for lbl in raw_labels
    ]
    return cluster_ids, updated_centroids


def sanitize_folder_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {" ", "-", "_"} else "_" for ch in name).strip()
    return cleaned or "Unnamed"


def _is_still_a_real_organized_copy(path: Path, organized_inodes: frozenset[tuple[int, int]]) -> bool:
    """Whether destroying/replacing `path` cannot lose any user data.

    True when `path` is a symlink (a pure pointer -- never the only copy of
    the bytes), or when it's still a hard link sharing an inode with a photo
    CURRENTLY present somewhere in the organized archive (so the real
    content survives elsewhere even after this link is gone or
    overwritten). `st_nlink > 1` alone is not sufficient proof of this: a
    user could replace the link with their own unrelated file that happens
    to be hard-linked elsewhere too -- comparing identity against the
    actual still-organized photos is the only reliable check.
    """
    try:
        if path.is_symlink():
            return True
        st = path.stat()
        return (st.st_dev, st.st_ino) in organized_inodes
    except OSError:
        return False


def ensure_link(
    target_path: Path,
    link_path: Path,
    dry_run: bool,
    link_style: str = "hardlink",
    owned_paths: set[str] | None = None,
    archive_root: Path | None = None,
    organized_inodes: frozenset[tuple[int, int]] | None = None,
) -> bool:
    """Link link_path to target_path without duplicating file content.

    `link_style="hardlink"` (default) prefers a hard link: on Windows/NTFS
    (and under WSL's DrvFs mounts for /mnt/c, /mnt/d, etc.), a symlink
    created from WSL is a WSL-only reparse point that Explorer, Photos, and
    PowerShell do not recognize (it shows up as an empty, broken 0-byte
    entry outside WSL). A hard link is a real NTFS directory entry,
    indistinguishable from the original file to any Windows app, as long as
    both paths are on the same volume (true here, since by_person/ lives
    inside organized_dir). Falls back to a symlink only if hard-linking
    isn't possible (e.g. a cross-device setup). `link_style="symlink"`
    skips the hard-link attempt and always symlinks.

    `owned_paths` is the set of link paths this tool created/verified on a
    previous run (see run_people_index's manifest). If something already
    sits at `link_path` that is NOT already correctly linked to
    `target_path` AND is not a path this tool previously owned, it is left
    untouched and this returns False -- a user's unrelated file must never
    be silently deleted just because a new cluster/name happens to want the
    same path.

    `archive_root` (normally by_person_dir), when given, refuses to link
    anywhere that doesn't resolve inside it -- e.g. a cluster folder
    replaced with a symlink pointing outside the archive entirely.
    `.resolve()` handles this directly: it follows any symlink actually
    present among link_path's existing ancestors and
    simply normalizes the (normal, non-existent-yet) rest, so a brand new
    cluster folder is never mistaken for an escape.

    `organized_inodes` (normally every currently-organized photo's
    (st_dev, st_ino), from `run_people_index`), when given, adds a second
    check before overwriting a pre-existing, previously-owned `link_path`:
    `owned_paths` alone only proves this tool verified it as correct on a
    PREVIOUS run, not that it still is -- a user could have replaced it
    with their own file at the exact same path since then, or it could now
    be the last surviving copy of different content this run is about to
    re-point elsewhere. Unlinking it is only safe when it's still a symlink
    or still a hard link to a photo presently in the archive. Omitted
    (None), the check is skipped, preserving plain `owned_paths`-only
    behavior for direct callers that don't track this.
    """
    if dry_run:
        return True
    owned_paths = owned_paths or set()
    if archive_root is not None:
        root_resolved = archive_root.resolve()
        resolved_parent = link_path.parent.resolve()
        if resolved_parent != root_resolved and root_resolved not in resolved_parent.parents:
            print(
                f"[WARN] Refusing to link outside the archive root ({archive_root}): {link_path}"
            )
            return False
    try:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink() or link_path.exists():
            try:
                already_correct = link_path.samefile(target_path)
            except OSError:
                already_correct = False
            if already_correct:
                return True
            if str(link_path) not in owned_paths:
                print(
                    f"[WARN] Refusing to overwrite {link_path}: it is not a link this "
                    f"tool created, and it doesn't already point at {target_path}."
                )
                return False
            if organized_inodes is not None and not _is_still_a_real_organized_copy(
                link_path, organized_inodes
            ):
                print(
                    f"[WARN] Refusing to overwrite {link_path}: cannot verify it is "
                    f"still safe to replace (it may have been replaced by an "
                    f"unrelated file, or may be the last surviving copy of its "
                    f"current content)."
                )
                return False
            link_path.unlink()
        # A symlink's target is resolved relative to the symlink's OWN
        # parent directory, not the current working directory at creation
        # time -- a relative target_path (e.g. "2026-01/a.jpg") written at
        # by_person/Alice/a.jpg would incorrectly resolve against
        # by_person/Alice/, not organized_dir. Always use an absolute target
        # so the link resolves correctly regardless of where it lives.
        absolute_target = str(Path(target_path).resolve())
        if link_style == "symlink":
            os.symlink(absolute_target, str(link_path))
        else:
            try:
                os.link(str(target_path), str(link_path))
            except OSError:
                os.symlink(absolute_target, str(link_path))
        return True
    except OSError as exc:
        print(f"[WARN] Could not link {link_path} -> {target_path}: {exc}")
        return False


def _face_bbox_area(entry: FaceEntry) -> int:
    return max(0, entry.right - entry.left) * max(0, entry.bottom - entry.top)


def _rank_cluster_faces(entries: list[FaceEntry], centroid: np.ndarray) -> list[FaceEntry]:
    """Order a cluster's faces from most to least representative: closest to
    the cluster centroid first (primary), then larger bounding-box area as a
    cheap stand-in for image quality/clarity (secondary, since adding a real
    sharpness metric here would mean re-reading and re-scoring every photo).
    Keeps at most one face per source photo so a sheet shows distinct photos
    rather than repeated crops of the same one."""

    def sort_key(entry: FaceEntry) -> tuple[float, int]:
        distance = float(np.linalg.norm(np.array(entry.encoding) - centroid))
        return (distance, -_face_bbox_area(entry))

    ranked: list[FaceEntry] = []
    seen_photos: set[str] = set()
    for entry in sorted(entries, key=sort_key):
        if entry.photo_path in seen_photos:
            continue
        seen_photos.add(entry.photo_path)
        ranked.append(entry)
    return ranked


# face_recognition.load_image_file() opens the photo with plain
# Image.open(...).convert(mode) and does NOT apply EXIF orientation, so
# entry.top/right/bottom/left are coordinates in the photo's RAW (as-stored)
# pixel grid, not its displayed/rotated orientation. Mirrors
# PIL.ImageOps.exif_transpose's own orientation-tag-to-transpose mapping, so
# the crop can be rotated for display AFTER being taken from the same raw
# grid the bounding box was computed against.
_EXIF_ORIENTATION_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _crop_face(entry: FaceEntry, crop_size: tuple[int, int]) -> Image.Image | None:
    """Crop a padded square around one face's bounding box in its source
    photo. Returns None instead of raising if the photo has since been
    moved/deleted or can't be decoded, so the caller can fall back to the
    next-best candidate instead of losing the whole sheet."""
    try:
        with Image.open(entry.photo_path) as im:
            orientation = im.getexif().get(0x0112, 1)
            im_rgb = im.convert("RGB")
            width, height = im_rgb.size
            pad_x = int((entry.right - entry.left) * 0.3)
            pad_y = int((entry.bottom - entry.top) * 0.3)
            left = max(0, entry.left - pad_x)
            top = max(0, entry.top - pad_y)
            right = min(width, entry.right + pad_x)
            bottom = min(height, entry.bottom + pad_y)
            if right <= left or bottom <= top:
                return None
            crop = im_rgb.crop((left, top, right, bottom))
            transpose_method = _EXIF_ORIENTATION_TRANSPOSE.get(orientation)
            if transpose_method is not None:
                crop = crop.transpose(transpose_method)
            crop.thumbnail(crop_size, Image.Resampling.LANCZOS)
            return crop.copy()
    except Exception:
        return None


def _render_face_sheet(
    title: str, tiles: list[tuple[Image.Image, str]], crop_size: tuple[int, int]
) -> Image.Image:
    """Lay out face crops in a single row with a title bar and a one-line
    caption under each tile (used for both per-cluster and unclustered
    sheets)."""
    font = ImageFont.load_default()
    pad = 12
    caption_h = 18
    header_h = 30
    cell_w = crop_size[0] + pad
    cell_h = crop_size[1] + caption_h + pad

    canvas_w = pad + max(1, len(tiles)) * cell_w
    canvas_h = header_h + pad + cell_h
    sheet = Image.new("RGB", (canvas_w, canvas_h), color=(28, 30, 34))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 8), title, fill=(240, 244, 248), font=font)

    for idx, (crop, caption) in enumerate(tiles):
        x0 = pad + idx * cell_w
        y0 = header_h + pad
        draw.rectangle(
            [x0 - 2, y0 - 2, x0 + crop_size[0] + 2, y0 + crop_size[1] + caption_h],
            outline=(70, 76, 86),
            fill=(38, 41, 47),
        )
        ox = x0 + (crop_size[0] - crop.width) // 2
        oy = y0 + (crop_size[1] - crop.height) // 2
        sheet.paste(crop, (ox, oy))
        draw.text((x0 + 2, y0 + crop_size[1] + 2), caption[:24], fill=(220, 226, 234), font=font)

    return sheet


def _face_sheet_filename(cid: str) -> str | None:
    # Stable IDs generated by this toolkit use cluster_NNN (or unclustered).
    # Never use arbitrary IDs loaded from JSON as filesystem paths.
    if cid == "unclustered" or re.fullmatch(r"cluster_[0-9]{3,}", cid):
        return f"{cid}.jpg"
    return None


def _face_sheet_digest(path: Path) -> str | None:
    """Return the content identity of a regular, non-symlink sheet."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _load_face_sheet_manifest(path: Path) -> dict[str, str]:
    """Trust only validated names and recorded digests, never legacy names alone."""
    _refuse_symlink(path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        files = loaded.get("files") if isinstance(loaded, dict) else None
        if not isinstance(files, dict) or loaded.get("version") != 1:
            print("[WARN] Face-review manifest has no verified sheet digests; "
                  "preserving existing sheets as unowned.")
            return {}
        return {
            name: digest for name, digest in files.items()
            if isinstance(name, str) and name.endswith(".jpg")
            and _face_sheet_filename(name[:-4]) == name
            and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
        }
    except (OSError, ValueError, TypeError):
        print("[WARN] Could not read face-review manifest; preserving existing sheets.")
        return {}


def _save_face_sheet_manifest(path: Path, files: dict[str, str]) -> None:
    """Use a fresh exclusive temporary file; a predictable .tmp may be a hard link."""
    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".face-manifest-",
            suffix=".tmp", delete=False,
        ) as f:
            tmp_path = Path(f.name)
            json.dump({"version": 1, "files": files}, f, indent=2, sort_keys=True)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_face_sheet_atomically(sheet: Image.Image, out_path: Path) -> str:
    """Replace a verified sheet via a fresh file, without writing through aliases."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=out_path.parent, prefix=".face-sheet-",
            suffix=".tmp", delete=False,
        ) as f:
            tmp_path = Path(f.name)
            sheet.save(f, format="JPEG", quality=88)
        digest = _face_sheet_digest(tmp_path)
        if digest is None:
            raise OSError(f"Could not verify rendered face sheet: {out_path}")
        tmp_path.replace(out_path)
        return digest
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def build_face_review_sheets(
    all_entries: list[FaceEntry],
    cluster_ids: list[str],
    updated_centroids: dict[str, list[float]],
    names_map: dict[str, str],
    output_dir: Path,
    dry_run: bool,
) -> None:
    """Generate one review-sheet JPEG per cluster (plus one for unclustered
    faces) in <output_dir>/_face_review/, showing a handful of representative
    face crops so a cluster can be identified/named without opening every
    photo in it. Purely a visual aid regenerated from scratch each run: never
    reads or writes anything under by_person/, never touches source photos,
    and (outside dry_run) deletes any previously generated sheet whose
    cluster no longer exists (renamed/merged/removed) since nothing else
    depends on these files staying around.

    The manifest records a digest of every generated sheet. Existing files
    are overwritten or removed only when their current bytes still match
    that record. This preserves files users replaced or edited in the review
    directory, even if they have the same filename.
    """
    review_dir = output_dir / FACE_REVIEW_DIR_NAME
    _refuse_symlink(review_dir)
    if review_dir.resolve().parent != output_dir.resolve():
        raise ValueError(f"Refusing face-review directory outside archive: {review_dir}")
    manifest_path = output_dir / FACE_REVIEW_MANIFEST_FILENAME
    owned_files = _load_face_sheet_manifest(manifest_path)
    written_files: dict[str, str] = {}

    def _write_sheet(cid: str, title: str, tiles: list[tuple[Image.Image, str]]) -> None:
        filename = _face_sheet_filename(cid)
        if filename is None:
            print(f"[WARN] Refusing invalid face-review cluster ID: {cid!r}")
            return
        out_path = review_dir / filename
        if out_path.is_symlink() or out_path.resolve().parent != review_dir.resolve():
            print(f"[WARN] Refusing unsafe face-review path: {out_path}")
            return
        if out_path.exists():
            old_digest = owned_files.get(filename)
            if old_digest is None or _face_sheet_digest(out_path) != old_digest:
                print(f"[WARN] Refusing to overwrite unowned or modified sheet: {out_path}")
                return
        if not dry_run:
            sheet = _render_face_sheet(title, tiles, FACE_REVIEW_CROP_SIZE)
            review_dir.mkdir(parents=True, exist_ok=True)
            written_files[filename] = _write_face_sheet_atomically(sheet, out_path)

    by_cluster: dict[str, list[FaceEntry]] = defaultdict(list)
    for entry, cid in zip(all_entries, cluster_ids):
        by_cluster[cid].append(entry)

    for cid, entries in sorted(by_cluster.items()):
        if cid == "unclustered":
            continue
        centroid = np.array(updated_centroids.get(cid))
        if centroid.size == 0:
            continue
        ranked = _rank_cluster_faces(entries, centroid)

        tiles: list[tuple[Image.Image, str]] = []
        for entry in ranked:
            if len(tiles) >= FACE_REVIEW_MAX_FACES_PER_SHEET:
                break
            crop = _crop_face(entry, FACE_REVIEW_CROP_SIZE)
            if crop is None:
                continue
            tiles.append((crop, Path(entry.photo_path).name))
        if not tiles:
            # Every candidate photo for this cluster was missing/unreadable;
            # skip the sheet rather than writing an empty/misleading one.
            continue

        assigned_name = names_map.get(cid, "").strip()
        title = f"{cid}" + (f" ({assigned_name})" if assigned_name else "") + f" -- {len(entries)} face(s)"
        _write_sheet(cid, title, tiles)

    unclustered_entries = by_cluster.get("unclustered", [])
    if unclustered_entries:
        tiles = []
        for entry in unclustered_entries[:FACE_REVIEW_MAX_UNCLUSTERED]:
            crop = _crop_face(entry, FACE_REVIEW_CROP_SIZE)
            if crop is None:
                continue
            # Each tile is captioned with its own photo, not a shared label --
            # these faces were NOT grouped together, so nothing here should
            # suggest they're the same person.
            tiles.append((crop, Path(entry.photo_path).name))
        if tiles:
            title = f"unclustered -- {len(unclustered_entries)} ungrouped face(s), not necessarily the same person"
            _write_sheet("unclustered", title, tiles)

    if not dry_run:
        for stale_name, expected_digest in owned_files.items():
            if stale_name in written_files:
                continue
            stale_path = review_dir / stale_name
            # Both the filename and the contents must still match the
            # validated manifest. Never follow or remove an unowned alias.
            if stale_path.is_symlink() or stale_path.resolve().parent != review_dir.resolve():
                continue
            if _face_sheet_digest(stale_path) == expected_digest:
                stale_path.unlink()
            elif stale_path.exists():
                print(f"[WARN] Preserving modified face-review file: {stale_path}")
        _save_face_sheet_manifest(manifest_path, written_files)


def run_people_index(
    organized_dir: Path,
    detection_model: str = "hog",
    config: ToolkitConfig | None = None,
    dry_run: bool = True,
) -> None:
    # A mutable dataclass instance as a default argument would be created
    # ONCE at function-definition time and shared across every call that
    # omits config= -- if anything ever mutated it in place, that would leak
    # into unrelated calls. Build a fresh instance per call instead.
    if config is None:
        config = ToolkitConfig()
    eps = config.faces.dbscan_eps
    min_samples = config.faces.dbscan_min_samples
    by_person_dir = organized_dir / "by_person"
    cache_path = organized_dir / "face_cache.pkl"
    centroids_path = organized_dir / "cluster_centroids.json"
    names_map_path = organized_dir / "people_names.json"
    index_csv_path = organized_dir / "people_index.csv"
    samples_csv_path = organized_dir / "cluster_samples.csv"
    manifest_path = organized_dir / MANIFEST_FILENAME

    owned_paths = load_manifest(manifest_path)

    def _safe_to_remove_link(path: Path) -> bool:
        """A stale path may only be unlinked when doing so cannot destroy the
        user's only remaining copy of the data. A symlink is just a pointer,
        so removing it never destroys data -- but only if it's still
        actually a symlink (a user may have replaced it with a real file at
        the same path). A hard link shares its inode with the original photo
        and/or other links, so it is only safe to drop if that inode still
        belongs to a photo CURRENTLY present somewhere in the organized
        archive -- `st_nlink > 1` alone is not proof of this: a user could
        replace the link with their own unrelated file that happens to be
        hard-linked elsewhere too, or the original organized photo could
        have been deleted, making this link the LAST surviving copy of the
        bytes."""
        return _is_still_a_real_organized_copy(path, organized_inodes)

    def _remove_stale_links(desired_paths: set[str]) -> None:
        """Remove by_person/ links this tool created on a previous run that
        are no longer part of the current desired set (renamed cluster,
        removed photo, etc.) -- never touches anything not in `owned_paths`,
        never a path outside this archive's own by_person/ directory (a
        copied/relocated archive's manifest can still list another archive's
        paths verbatim), and never a path that isn't verifiably safe to
        remove, i.e. it might be the last surviving copy of a photo's bytes
        or may have been replaced by an unrelated user file. No-op (besides
        logging) in dry_run."""
        stale = owned_paths - desired_paths
        if not stale:
            return
        by_person_root = by_person_dir.resolve()
        for stale_path_str in stale:
            stale_path = Path(stale_path_str)
            try:
                resolved = stale_path.resolve()
            except OSError:
                continue
            if resolved != by_person_root and by_person_root not in resolved.parents:
                print(
                    f"[WARN] Refusing to remove stale link outside this archive's "
                    f"by_person/ directory: {stale_path}"
                )
                continue
            if not stale_path.exists() and not stale_path.is_symlink():
                continue  # already gone -- nothing to do
            if dry_run:
                print(f"[DRY-RUN] Would remove stale by_person/ link: {stale_path}")
                continue
            if not _safe_to_remove_link(stale_path):
                print(
                    f"[WARN] Refusing to remove {stale_path}: cannot verify it is "
                    f"safe to delete (may be the last copy of this photo, or no "
                    f"longer the link this tool created)."
                )
                continue
            try:
                stale_path.unlink()
                try:
                    stale_path.parent.rmdir()  # only succeeds if now empty
                except OSError:
                    pass
            except OSError as exc:
                print(f"[WARN] Could not remove stale link {stale_path}: {exc}")

    photos = iter_organized_photos(organized_dir)
    # Every currently-organized photo's identity, used to tell a genuine
    # surviving hard link apart from a coincidence -- see
    # _is_still_a_real_organized_copy.
    organized_inode_set: set[tuple[int, int]] = set()
    for _p in photos:
        try:
            _st = _p.stat()
            organized_inode_set.add((_st.st_dev, _st.st_ino))
        except OSError:
            pass
    organized_inodes: frozenset[tuple[int, int]] = frozenset(organized_inode_set)
    cache = load_cache(cache_path)

    all_entries: list[FaceEntry] = []
    updated_count = 0
    failed_count = 0

    for photo in photos:
        key = str(photo)
        fingerprint = _cache_fingerprint(photo, detection_model)

        cached_item = cache.get(key)
        if cached_item and cached_item.get("fingerprint") == fingerprint:
            for item in cached_item.get("faces", []):
                all_entries.append(FaceEntry(**item))
            continue

        try:
            entries = extract_faces_for_photo(photo, model=detection_model)
        except Exception as exc:
            print(f"[WARN] Skipping unreadable photo {photo}: {exc}")
            # Do NOT cache this as "0 faces" -- a transient failure (locked
            # file, momentary I/O error, etc.) must be retried on the next
            # run instead of being trusted forever.
            failed_count += 1
            continue

        cache[key] = {
            "fingerprint": fingerprint,
            "faces": [entry.__dict__ for entry in entries],
        }
        all_entries.extend(entries)
        updated_count += 1

        # Face encoding is the slow step; persist progress periodically so a
        # killed/crashed run doesn't lose all re-encoding work done so far.
        if not dry_run and updated_count % CACHE_SAVE_EVERY == 0:
            save_cache(cache_path, cache)

    if not dry_run and updated_count > 0:
        save_cache(cache_path, cache)

    if not all_entries:
        if failed_count > 0:
            # An incomplete scan (one or more photos failed to process this
            # run) must never be treated as proof that no faces exist
            # anywhere -- that would wipe every previously-created link and
            # name/cluster mapping based on partial information instead of a
            # genuinely empty result.
            print(
                f"[WARN] {failed_count} of {len(photos)} photo(s) could not be processed "
                f"this run; leaving all existing links/output untouched instead of "
                f"treating this as a confirmed zero-faces result."
            )
            return
        print(f"No faces detected across {len(photos)} photos (dry_run={dry_run}).")
        _remove_stale_links(set())  # nothing is wanted anymore -- reconcile away all prior links
        # A reliable (not failed_count>0) zero-faces result also means no
        # cluster has any faces left, so any previously generated
        # _face_review/ sheet is stale and should be reconciled away too.
        build_face_review_sheets([], [], {}, {}, organized_dir, dry_run=dry_run)
        if not dry_run:
            save_manifest(manifest_path, set())
            # A previous run's rows must not keep misrepresenting the
            # current (empty) state -- e.g. all faces/photos removed, or a
            # cache/config change makes none match anymore.
            _atomic_write_csv(
                index_csv_path,
                fieldnames=[
                    "person_or_cluster", "cluster_id", "dbscan_label", "face_index",
                    "photo_path", "link_path", "link_status", "bbox_top_right_bottom_left",
                ],
                rows=[],
            )
            _atomic_write_csv(
                samples_csv_path,
                fieldnames=["cluster_id", "assigned_name", "photo_count", "sample_photos"],
                rows=[],
            )
        return

    vectors = np.array([e.encoding for e in all_entries], dtype=np.float64)
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit_predict(vectors)

    previous_centroids, centroids_safe_to_write = load_centroids(centroids_path, dry_run=dry_run)
    reserved_ids = frozenset(_existing_names_map_keys(names_map_path))
    cluster_ids, updated_centroids = assign_stable_cluster_ids(
        labels, vectors, previous_centroids,
        max_match_dist=config.faces.cluster_match_max_distance,
        reserved_ids=reserved_ids,
    )
    if not dry_run and centroids_safe_to_write:
        save_centroids(centroids_path, updated_centroids)

    names_map = load_or_update_names_map(names_map_path, cluster_ids, dry_run=dry_run)

    if failed_count == 0:
        build_face_review_sheets(
            all_entries, cluster_ids, updated_centroids, names_map, organized_dir, dry_run=dry_run,
        )
    else:
        print("[WARN] Incomplete face scan; leaving existing face-review sheets unchanged.")

    cluster_photos: dict[str, list[str]] = defaultdict(list)
    index_rows: list[dict] = []
    links_created = 0
    desired_paths: set[str] = set()
    successfully_linked_paths: set[str] = set()

    for entry, cid, raw_lbl in zip(all_entries, cluster_ids, labels):
        custom_name = names_map.get(cid, "").strip()
        person_label = custom_name if custom_name else cid
        folder_label = sanitize_folder_name(person_label)

        target = Path(entry.photo_path)
        ym_folder = target.parent.name if target.parent.name else "unknown"
        link_name = f"{ym_folder}__{target.name}"
        link_path = by_person_dir / folder_label / link_name
        desired_paths.add(str(link_path))

        link_ok = ensure_link(
            target, link_path, dry_run=dry_run,
            link_style=config.faces.link_style, owned_paths=owned_paths,
            archive_root=by_person_dir, organized_inodes=organized_inodes,
        )
        if link_ok:
            links_created += 1
            successfully_linked_paths.add(str(link_path))

        if entry.photo_path not in cluster_photos[cid]:
            cluster_photos[cid].append(entry.photo_path)

        index_rows.append({
            "person_or_cluster": person_label,
            "cluster_id": cid,
            "dbscan_label": int(raw_lbl),
            "face_index": entry.face_index,
            "photo_path": entry.photo_path,
            # Only report the link path as real once it's actually verified
            # to exist -- a failed/refused link must not be asserted here as
            # if it succeeded.
            "link_path": str(link_path) if link_ok else "",
            "link_status": "ok" if link_ok else "failed",
            "bbox_top_right_bottom_left": f"{entry.top},{entry.right},{entry.bottom},{entry.left}",
        })

    # Remove any link this tool owned on a previous run that isn't part of
    # the current desired set (renamed cluster, merged cluster, removed
    # photo, etc.). Ownership going forward is only claimed for links
    # actually verified/created this run, not merely attempted ones that
    # may have been refused.
    _remove_stale_links(desired_paths)
    if not dry_run:
        save_manifest(manifest_path, successfully_linked_paths)

    sample_rows: list[dict] = []
    for cid in sorted(cluster_photos.keys()):
        p_list = cluster_photos[cid]
        custom_name = names_map.get(cid, "").strip()
        sample_rows.append({
            "cluster_id": cid,
            "assigned_name": custom_name,
            "photo_count": len(p_list),
            "sample_photos": " | ".join(p_list[:5]),
        })

    if not dry_run:
        _atomic_write_csv(
            index_csv_path,
            fieldnames=[
                "person_or_cluster",
                "cluster_id",
                "dbscan_label",
                "face_index",
                "photo_path",
                "link_path",
                "link_status",
                "bbox_top_right_bottom_left",
            ],
            rows=index_rows,
        )

        _atomic_write_csv(
            samples_csv_path,
            fieldnames=["cluster_id", "assigned_name", "photo_count", "sample_photos"],
            rows=sample_rows,
        )

    unique_clusters = len([c for c in cluster_photos if c != "unclustered"])
    print(
        f"Done | dry_run={dry_run} | photos_scanned={len(photos)} | "
        f"newly_encoded={updated_count} | faces_total={len(all_entries)} | "
        f"clusters={unique_clusters} | links={links_created}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster faces and build a people index.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    parser.add_argument(
        "--organized-dir",
        type=Path,
        required=True,
        help="Folder organize_media.py sorted photos into.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write cache, JSON/CSV files, and links (default is dry-run).",
    )
    parser.add_argument(
        "--detection-model",
        choices=["hog", "cnn"],
        default="hog",
        help="Face detector backend: 'hog' is faster on CPU; 'cnn' is slower/more accurate.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML file overriding tuning/policy defaults, including "
        "DBSCAN eps/min_samples and hardlink-vs-symlink preference "
        "(see organizer_config.example.toml). Omit to use built-in defaults.",
    )
    args = parser.parse_args()
    run_people_index(
        organized_dir=args.organized_dir,
        detection_model=args.detection_model,
        config=load_config(args.config),
        dry_run=not args.apply,
    )


if __name__ == "__main__":
    main()
