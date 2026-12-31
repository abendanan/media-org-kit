#!/usr/bin/env python3
"""
File: organize_media.py

Part of the scripts_album toolkit. Run with --version to print the current
version; see CHANGELOG.md in the repository root for release history.

Prerequisite — Run init_env.sh first (or the relevant parts of it):
  Before running this script, run `init_env.sh` (or the parts that apply to
  your setup) so that system tools (`ffmpeg`, `exiftool`) and the virtual
  environment at `~/venvs/photo-organizer` are created and populated with
  `pillow`, `opencv-python<5`, `imagehash`, and `numpy`.

Media organizer for photos and videos on WSL / Linux.

Features:
- Scans one or more `--source-dir` folders (repeat the flag for more than
  one) for both photo and video extensions -- there's no separate "photos"
  vs. "videos" folder, since media type is detected per-file by extension
  regardless of which source it came from (missing source folders are
  logged cleanly and skipped without error).
- Skips non-media files (rabbi-photos.txt is an example note/list file; all
  non-media extensions are also skipped), ignored filename prefixes
  (IGNORED_FILE_PREFIXES, e.g., .trashed-*), trash/cache/thumbnail folders
  and files (.thumbnails, .googleCache, .globalTrash, .gs, .gs_fs0,
  .motion_share_temp, .nomedia, .database_uuid), and ignored system/review
  folders.
- Skips WhatsApp 'Sent' and 'Private' folders specifically.
- Extracts EXIF dates & GPS coordinates for photos, parses dates from filenames
  (including WhatsApp patterns), and falls back safely to file mtime, recording
  `date_source` (`exif`, `filename`, `mtime`, or `none`).
- Deduplicates exact copies (SHA-256), which are skipped outright, and flags
  near-duplicates (pHash+dHash agreement) for review -- review-only by
  default: both photos stay on the normal YYYY-MM timeline, with the
  near-duplicate finding and an advisory "likely preferred copy" recorded in
  the audit and a side-by-side sheet, never auto-quarantined.
- Flags blurry photos (Laplacian variance) and saves a face-aware sharpened
  copy into _blur_review ONLY when sharpness improves by at least the
  configured minimum gain ratio (see `organizer_config.example.toml`). Face
  masking during this step is best-effort (Haar can miss profile/tilted
  faces), not a guarantee -- it never affects the original file either way.
- Sorts kept media into YYYY-MM folders. With the opt-in `--detect-faces`
  flag, also runs an approximate Haar face count per photo (labeled as an
  estimate) and (over)writes `people_index_todo.csv`, a rough starter list --
  `build_people_index.py`'s own independent, more accurate dlib-based
  detection is the reliable source for actual people-indexing. A run without
  `--detect-faces` leaves any existing `people_index_todo.csv` (and the
  `faces` review sheet) from a previous `--detect-faces` run untouched,
  rather than overwriting it with an empty one.
- Always writes `pipeline_audit.csv` in `output-dir` (even in dry-run) with rich
  inspection columns (`date_source`, `blur_status`, `resolution`, `file_size_kb`)
  plus end-of-run `YYYY-MM` and action summary breakdowns.
- Optional `--contact-sheets` flag generates compact JPEG thumbnail grids per
  detection category (`sheet_blurry_*.jpg`, `sheet_near_duplicates_*.jpg`,
  `sheet_quarantine_*.jpg`, `sheet_faces_*.jpg`, `sheet_mtime_dates_*.jpg`)
  inside `<output-dir>/_review_sheets/` so you can visually tune thresholds
  before running `--apply`.
- Maintains a persisted dedup index (`<output-dir>/dedup_index.json`) of
  every photo already organized, so re-running on overlapping/re-imported
  source material (not just within a single run) is safe: new photos are
  checked against the whole archive, not only against each other. If the
  index is missing or fails to load, it's automatically rebuilt by scanning
  `--output-dir`; `--rebuild-index` forces that rebuild on demand.
- Optional `--config path/to/file.toml` loads policy/tuning overrides (blur
  threshold, dedup sensitivity, folder/filename format, WhatsApp quarantine
  policy) from `organizer_config.example.toml`; everything has a sane
  built-in default, so a config file is never required.

See CHANGELOG.md in the repository root for release history.

How to Run It Safely:
1. Activate your venv in your current Ubuntu/WSL shell and confirm it is active:
       source ~/venvs/photo-organizer/bin/activate
       echo "$VIRTUAL_ENV"
       cd /path/to/scripts_album

2. Run a dry run with audit CSV + visual contact sheets (no source files moved).
   Repeat --source-dir for more than one folder (e.g. a phone export and a
   separate WhatsApp backup):
       python organize_media.py \
         --source-dir "/path/to/your/phone_export" \
         --source-dir "/path/to/your/whatsapp_backup" \
         --output-dir /tmp/test_album/out \
         --contact-sheets

3. Inspect `/tmp/test_album/out/pipeline_audit.csv` and the JPEG sheets in
   `/tmp/test_album/out/_review_sheets/`, adjust thresholds via
   `--config your_config.toml` (see `organizer_config.example.toml`) if
   needed, then run with `--apply` when ready.
"""

from __future__ import annotations

import os

# Suppress noisy OpenCV C++ warnings (such as TIFF null-byte tag warnings from
# libtiff/grfmt_tiff.cpp) before cv2 initializes its logging backend.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

import argparse
import bisect
import csv
import hashlib
import json
import logging
import math
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFile, ImageFont, ImageOps

from config import VERSION, ToolkitConfig, load_config, validate_naming_config

# Register HEIC/HEIF decoding with Pillow (iPhone default photo format).
# Without this, Pillow/OpenCV silently fail to read .heic/.heif files --
# extract_exif_metadata() and the phash/dhash block both swallow the
# resulting exception, and detect_faces_and_blur() gets None from
# cv2.imread() -- so a HEIC photo would get no date, no GPS, no blur score,
# and critically no near-duplicate detection, with no warning logged.
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

# Avoid OpenCV thread thrashing / slowdowns on WSL2 DrvFs (/mnt/c, /mnt/d)
try:
    cv2.setNumThreads(1)
except Exception:
    pass

# --- Extensions & Exclusions ---
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".m4v"}
ALL_MEDIA_EXTS = PHOTO_EXTS | VIDEO_EXTS

IGNORED_FILENAMES = {
    "thumbs.db",
    ".ds_store",
    "desktop.ini",
    "rabbi-photos.txt",  # Example non-media/note file; add other note/list names as needed
    ".nomedia",
    ".database_uuid",
}
IGNORED_FILE_PREFIXES = (
    ".trashed-",
)
IGNORED_DIR_NAMES = {
    "thumbs",
    ".thumbnails",
    ".googlecache",
    ".globaltrash",
    ".gs",
    ".gs_fs0",
    ".motion_share_temp",
    "sent",
    "private",
    "_quarantine",
    "_duplicates_whatsapp",
    "_blur_review",
    "_review_sheets",
    "__pycache__",
}

# --- Tuning not controlled by config.py (internal/implementation detail,
#     not organization policy -- see organizer_config.example.toml for the
#     user-facing knobs: blur threshold, dedup distances, naming, WhatsApp
#     policy) ---
PROGRESS_EVERY = 250            # Log a live status line every N files/items
MAX_FACE_DETECT_DIM = 1600      # Cap longest edge for Haar face detection (0 = full res)
RELIABLE_DATE_SOURCES = {"exif", "filename"}  # date_source values tied to the
                                 # real capture time, used to pre-filter near-
                                 # duplicate comparisons (see Stage 3b/4)

DEDUP_INDEX_FILENAME = "dedup_index.json"

AUDIT_FIELDNAMES = [
    "file",
    "action",
    "dest",
    "date",
    "date_source",
    "gps",
    "blur_status",
    "blur_score",
    "resolution",
    "file_size_kb",
    "detail",
]


@dataclass
class MediaRecord:
    source: Path
    media_type: str  # "photo" or "video"
    dt: datetime | None
    date_source: str  # "exif", "filename", "mtime", or "none"
    gps: str | None
    sha256: str
    phash: imagehash.ImageHash | None
    dhash: imagehash.ImageHash | None
    width: int
    height: int
    size_bytes: int
    is_whatsapp_any: bool
    is_whatsapp_sent: bool
    is_screenshot: bool
    blur_score: float | None
    # None means face detection was never attempted for this photo (the
    # default -- see --detect-faces), NOT that zero faces were found.
    face_count: int | None
    face_boxes: list[tuple[int, int, int, int]] | None = None
    # Set only when EXIF was the selected date source AND the filename
    # independently parses to a disagreeing date (see resolve_date).
    date_conflict: str | None = None


@dataclass
class SheetEntry:
    image_path: Path
    caption_lines: list[str]
    sort_key: float = 0.0
    # Optional second image + captions, for a side-by-side comparison entry
    # (currently only the near-duplicate review bucket uses this).
    image_path_b: Path | None = None
    caption_lines_b: list[str] = field(default_factory=list)


def setup_logging(dry_run: bool, output_dir: Path) -> tuple[logging.Logger, Path]:
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(tempfile.gettempdir()) / "photo-organizer-logs" if dry_run else output_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"organize_media_{run_stamp}.log"

    logger = logging.getLogger("organize_media")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger, log_path


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dms_to_decimal(dms: object, ref: object) -> float | None:
    try:
        d, m, s = dms  # type: ignore[misc]
        deg = float(d) + float(m) / 60.0 + float(s) / 3600.0
        if str(ref).upper() in {"S", "W"}:
            deg = -deg
        return deg
    except Exception:
        return None


def extract_exif_metadata(path: Path) -> tuple[list[datetime], str | None, int, int]:
    dates: list[datetime] = []
    gps_str: str | None = None
    width = 0
    height = 0

    try:
        with Image.open(path) as img:
            width, height = img.size
            exif = img.getexif()
            if exif:
                named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                # DateTimeOriginal/DateTimeDigitized normally live in the Exif
                # sub-IFD (tag 0x8769), not the root IFD0 -- img.getexif()'s
                # own .items() only covers the root IFD, so without this a
                # typical camera/phone JPEG's actual capture date is silently
                # missed.
                try:
                    exif_sub_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                except Exception:
                    exif_sub_ifd = {}
                if exif_sub_ifd:
                    named.update(
                        {ExifTags.TAGS.get(k, k): v for k, v in exif_sub_ifd.items()}
                    )
                for tag in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                    raw = named.get(tag)
                    if isinstance(raw, str):
                        cleaned = raw.strip()
                        if cleaned and not cleaned.startswith(("0000", "1904")):
                            for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                                try:
                                    dates.append(datetime.strptime(cleaned[:19], fmt))
                                    break
                                except ValueError:
                                    continue

                gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
                if gps_ifd:
                    lat = _dms_to_decimal(gps_ifd.get(2), gps_ifd.get(1))
                    lon = _dms_to_decimal(gps_ifd.get(4), gps_ifd.get(3))
                    if lat is not None and lon is not None:
                        gps_str = f"{lat:.6f},{lon:.6f}"
    except Exception:
        pass

    return dates, gps_str, width, height


def _match_filename_date(filename: str) -> tuple[datetime, bool] | None:
    """Like parse_date_from_filename, but also reports whether the matched
    pattern carried an actual time-of-day (True) or had to default H/M/S to
    midnight for lack of one (False) -- callers that compare this date
    against another source need to know how much of it to trust."""
    patterns = [
        # 2018-04-26-09-01-34 or WhatsApp Image 2017-08-17 at 10.00.04
        (r"(?P<Y>\d{4})[-_](?P<m>\d{2})[-_](?P<d>\d{2})(?:[-_T ]|\s+at\s+)(?P<H>\d{2})[-:.](?P<M>\d{2})[-:.](?P<S>\d{2})", True),
        # IMG_20200103_112731 or VID_20200103_112731
        (r"(?P<Y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[-_](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})", True),
        # IMG-20200623-WA0049
        (r"(?P<Y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[-_]WA\d+", False),
        # YYYY-MM-DD or YYYY_MM_DD
        (r"(?P<Y>\d{4})[-_](?P<m>\d{2})[-_](?P<d>\d{2})", False),
    ]
    for pattern, has_time in patterns:
        match = re.search(pattern, filename, re.IGNORECASE)
        if not match:
            continue
        gd = match.groupdict()
        try:
            dt = datetime(
                int(gd["Y"]),
                int(gd["m"]),
                int(gd["d"]),
                int(gd.get("H") or 0),
                int(gd.get("M") or 0),
                int(gd.get("S") or 0),
            )
        except ValueError:
            continue
        return dt, has_time

    # Bare Unix epoch timestamp filenames (seconds or milliseconds), e.g. the
    # default names many chat/banking apps give screenshots: "1796285354562.png".
    stem = Path(filename).stem
    if re.fullmatch(r"\d{13}", stem):
        try:
            return datetime.fromtimestamp(int(stem) / 1000), True
        except (ValueError, OverflowError, OSError):
            pass
    elif re.fullmatch(r"\d{10}", stem):
        try:
            return datetime.fromtimestamp(int(stem)), True
        except (ValueError, OverflowError, OSError):
            pass
    return None


def parse_date_from_filename(filename: str) -> datetime | None:
    match = _match_filename_date(filename)
    return match[0] if match is not None else None


def resolve_date(path: Path, exif_dates: list[datetime]) -> tuple[datetime | None, str, str | None]:
    """Return (resolved_datetime, date_source, date_conflict).

    date_source is exif/filename/mtime/none. Priority is strictly
    exif > filename > mtime > none, matching the documented behavior -- NOT
    "earliest date wins" across sources (that would let a bogus/earlier
    filename-parsed date silently override a genuine, later EXIF capture
    date). Within a single source that can yield multiple candidates (e.g.
    several valid EXIF date tags), the earliest of that source's own dates
    is kept.

    date_conflict is a human-readable note, or None. It's only ever set when
    EXIF was the selected source but the filename independently parses to a
    disagreeing date -- compared only at the filename pattern's own
    precision (a date-only filename is compared by calendar date alone,
    never assumed to carry a time-of-day or timezone). This never corrects
    or overrides the EXIF-selected date; it only surfaces the disagreement
    for the audit.
    """
    now_year = datetime.now().year

    def _sane(d: datetime) -> bool:
        return 1990 <= d.year <= now_year + 1

    sane_exif = sorted(d for d in exif_dates if _sane(d))
    fn_match = _match_filename_date(path.name)
    fn_dt, fn_has_time = fn_match if fn_match is not None else (None, False)
    fn_is_sane = fn_dt is not None and _sane(fn_dt)

    if sane_exif:
        exif_dt = sane_exif[0]
        date_conflict = None
        if fn_is_sane:
            disagrees = (exif_dt != fn_dt) if fn_has_time else (exif_dt.date() != fn_dt.date())
            if disagrees:
                fn_repr = fn_dt.isoformat() if fn_has_time else fn_dt.strftime("%Y-%m-%d")
                date_conflict = (
                    f"exif={exif_dt.isoformat()} vs filename={fn_repr}"
                    f"{'' if fn_has_time else ' (date-only)'}; using exif"
                )
        return exif_dt, "exif", date_conflict

    if fn_is_sane:
        return fn_dt, "filename", None

    try:
        mtime_dt: datetime | None = datetime.fromtimestamp(path.stat().st_mtime)
    except Exception:
        mtime_dt = None
    if mtime_dt is not None:
        return mtime_dt, "mtime", None
    return None, "none", None


def classify_path_and_type(path: Path) -> tuple[bool, bool, bool]:
    parts_lower = {p.lower() for p in path.parts}
    name_lower = path.name.lower()

    is_whatsapp_any = (
        "whatsapp" in parts_lower
        or "whatsapp" in name_lower
        or bool(re.search(r"[-_]wa\d+", name_lower))
    )
    is_whatsapp_sent = is_whatsapp_any and ("sent" in parts_lower)
    is_screenshot = (
        "screenshot" in parts_lower
        or "screenshots" in parts_lower
        or "screenshot" in name_lower
        or name_lower.startswith("scr_")
    )
    return is_whatsapp_any, is_whatsapp_sent, is_screenshot


def get_face_cascade(logger: logging.Logger | None = None) -> cv2.CascadeClassifier | None:
    """
    Load the Haar cascade for face detection. Returns None (instead of raising)
    if the XML is missing/empty, so a mismatched OpenCV build (e.g. opencv-python
    >=5 without bundled cascade data) disables face count/blur-masking rather
    than aborting the whole media scan.
    """
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        if logger is not None:
            logger.warning(
                "Haar cascade XML not found/empty at %s; continuing without face "
                "detection (face_count=0, no face-aware blur masking). Pin "
                "'opencv-python<5' or place haarcascade_frontalface_default.xml "
                "next to this script to re-enable it.",
                cascade_path,
            )
        return None
    return cascade


def _detect_faces_gray(
    gray: np.ndarray, face_cascade: cv2.CascadeClassifier, min_size_px: int = 40
) -> list[tuple[int, int, int, int]]:
    """
    Run Haar face detection on a grayscale image, optionally downscaling large
    images to MAX_FACE_DETECT_DIM while mapping boxes back to `gray` pixel coords.
    """
    h_orig, w_orig = gray.shape[:2]
    max_dim = max(h_orig, w_orig)
    scale = 1.0
    target = gray

    if MAX_FACE_DETECT_DIM > 0 and max_dim > MAX_FACE_DETECT_DIM:
        scale = MAX_FACE_DETECT_DIM / float(max_dim)
        new_w = max(1, round(w_orig * scale))
        new_h = max(1, round(h_orig * scale))
        target = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    scaled_min_size = max(24, round(min_size_px * scale))
    faces = face_cascade.detectMultiScale(
        target,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(scaled_min_size, scaled_min_size),
    )
    if faces is None or len(faces) == 0:
        return []

    if scale == 1.0:
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    inv_scale = 1.0 / scale
    mapped: list[tuple[int, int, int, int]] = []
    for (x, y, w, h) in faces:
        mx = round(x * inv_scale)
        my = round(y * inv_scale)
        mw = round(w * inv_scale)
        mh = round(h * inv_scale)
        mapped.append((mx, my, mw, mh))
    return mapped


def _load_bgr_image(path: Path) -> np.ndarray | None:
    """Decode an image to an OpenCV-style BGR array.

    Tries cv2.imread() first (fast path for formats OpenCV natively
    supports). Falls back to Pillow (which can read HEIC/HEIF once
    pillow_heif is registered, plus anything else OpenCV's codecs reject)
    so those formats still get blur/face scoring instead of silently
    returning nothing.
    """
    try:
        img = cv2.imread(str(path))
    except Exception:
        img = None
    if img is not None:
        return img

    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def detect_faces_and_blur(
    path: Path,
    face_cascade: cv2.CascadeClassifier | None,
    logger: logging.Logger | None = None,
    count_faces: bool = True,
) -> tuple[float | None, int | None, list[tuple[int, int, int, int]] | None]:
    """Return (blur_score, face_count, face_boxes).

    face_count/face_boxes are None (not 0/[]) whenever face detection wasn't
    actually attempted -- no cascade available (--skip-faces), count_faces
    disabled (the --detect-faces opt-in is off, the default), the image
    couldn't be decoded, or detection itself errored -- so callers can tell
    "not checked" apart from "checked, zero faces found".
    """
    img = _load_bgr_image(path)

    if img is None:
        if logger is not None:
            logger.warning("Could not decode image (unreadable/unsupported format): %s", path)
        return None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if face_cascade is None or not count_faces:
        return blur_score, None, None

    try:
        faces = _detect_faces_gray(gray, face_cascade, min_size_px=40)
    except Exception as exc:
        if logger is not None:
            logger.warning("Face detection error (%s) on %s; not counted", exc, path)
        return blur_score, None, None

    return blur_score, len(faces), faces


def gentle_face_aware_sharpen_if_improved(
    src_path: Path,
    dst_path: Path,
    face_cascade: cv2.CascadeClassifier | None,
    min_ratio: float,
    cached_faces: list[tuple[int, int, int, int]] | None = None,
) -> bool:
    """
    Apply a subtle unsharp mask outside detected face boxes.
    Saves to dst_path ONLY if sharpness improves meaningfully; otherwise keeps original.

    This is a best-effort, partial safeguard, not a guarantee: a face Haar
    fails to detect (e.g. a profile or tilted pose) gets no mask and is
    sharpened like any other region. It never affects the original file --
    the caller always saves the result to a separate review copy.

    `cached_faces`, when not None, is used as-is instead of re-running Haar
    here -- e.g. boxes already computed during the --detect-faces scan pass,
    so the same photo isn't detected twice.
    """
    img = _load_bgr_image(src_path)
    if img is None:
        return False

    orig_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orig_score = float(cv2.Laplacian(orig_gray, cv2.CV_64F).var())
    if orig_score <= 0.0:
        return False

    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(img, 1.25, blurred, -0.25, 0)

    if cached_faces is not None:
        faces = cached_faces
    elif face_cascade is not None:
        faces = _detect_faces_gray(orig_gray, face_cascade, min_size_px=40)
    else:
        faces = []
    mask = np.ones(img.shape[:2], dtype=np.float32)
    if faces:
        h_img, w_img = img.shape[:2]
        for (x, y, w, h) in faces:
            pad_x = int(w * 0.2)
            pad_y = int(h * 0.2)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(w_img, x + w + pad_x)
            y1 = min(h_img, y + h + pad_y)
            mask[y0:y1, x0:x1] = 0.0

    mask_3ch = np.repeat(mask[:, :, None], 3, axis=2)
    candidate = (sharpened * mask_3ch + img * (1.0 - mask_3ch)).astype(np.uint8)

    cand_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    cand_score = float(cv2.Laplacian(cand_gray, cv2.CV_64F).var())

    if (cand_score / orig_score) < min_ratio:
        return False

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite() returns False (not an exception) on failure -- e.g. no
    # encoder for the destination extension -- which must not be reported as
    # a successful sharpen.
    return bool(cv2.imwrite(str(dst_path), candidate, [int(cv2.IMWRITE_JPEG_QUALITY), 95]))


def find_near_duplicate_clusters(
    photos_with_hash: list[MediaRecord],
    phash_max_distance: int,
    dhash_max_distance: int,
) -> dict[Path, Path]:
    """Group near-duplicate photos (pHash+dHash agreement) and return a map
    of dropped-photo-source -> kept-winner-source.

    Pre-filters which pairs are even worth a hash comparison, using the
    resolved date, instead of comparing every photo against every other one.
    A date from exif/filename is tied to the real capture time, so two
    reliably-dated photos can only be near-duplicates if they were taken
    within a day of each other. A date derived from mtime is not reliable
    that way, but it IS a one-sided bound: a file's mtime is when it landed
    on disk (e.g. a WhatsApp download), and you can't receive a photo before
    it was taken, so mtime >= true capture date always holds. That means an
    mtime-dated photo still has to be compared against every other
    mtime-dated photo (no bound either way), but only against reliably-dated
    photos whose date is <= its mtime -- never against ones dated after it.
    A photo with no resolved date at all gives no information to prune with,
    so it's always compared against everything.
    """
    reliable_by_day: dict[date, list[int]] = {}
    reliable_sorted: list[tuple[datetime, int]] = []
    mtime_indices: list[int] = []
    nodate_indices: list[int] = []
    for idx, r in enumerate(photos_with_hash):
        if r.date_source in RELIABLE_DATE_SOURCES and r.dt is not None:
            reliable_by_day.setdefault(r.dt.date(), []).append(idx)
            reliable_sorted.append((r.dt, idx))
        elif r.dt is not None:
            mtime_indices.append(idx)
        else:
            nodate_indices.append(idx)
    reliable_sorted.sort(key=lambda item: item[0])
    reliable_sorted_dts = [dt for dt, _ in reliable_sorted]

    def candidate_indices(r1: MediaRecord) -> set[int]:
        """Indices worth comparing against r1, per the date pre-filter above."""
        if r1.dt is None:
            # No date at all: nothing to safely prune.
            return set(range(len(photos_with_hash)))
        if r1.date_source in RELIABLE_DATE_SOURCES:
            day = r1.dt.date()
            candidates = set(reliable_by_day.get(day - timedelta(days=1), ()))
            candidates.update(reliable_by_day.get(day, ()))
            candidates.update(reliable_by_day.get(day + timedelta(days=1), ()))
            candidates.update(
                j for j in mtime_indices if photos_with_hash[j].dt >= r1.dt
            )
        else:
            # mtime-dated: bound reliable candidates to those on or before
            # this mtime; no bound among other mtime-dated photos.
            pos = bisect.bisect_right(reliable_sorted_dts, r1.dt)
            candidates = {idx for _, idx in reliable_sorted[:pos]}
            candidates.update(mtime_indices)
        # No-date photos carry no information to bound against, so every
        # other photo must still consider them, regardless of its own date.
        candidates.update(nodate_indices)
        return candidates

    dropped_near_dup: dict[Path, Path] = {}
    visited: set[int] = set()

    for i, r1 in enumerate(photos_with_hash):
        if i in visited:
            continue
        cluster = [r1]
        visited.add(i)
        for j in sorted(candidate_indices(r1)):
            if j <= i or j in visited:
                continue
            r2 = photos_with_hash[j]
            assert r1.phash is not None and r2.phash is not None
            phash_match = (r1.phash - r2.phash) <= phash_max_distance
            dhash_match = (
                r1.dhash is not None
                and r2.dhash is not None
                and (r1.dhash - r2.dhash) <= dhash_max_distance
            )
            if phash_match and dhash_match:
                cluster.append(r2)
                visited.add(j)

        if len(cluster) > 1:
            winner = max(cluster, key=original_quality_score)
            for item in cluster:
                if item.source == winner.source:
                    continue
                # The cluster was grown transitively against the anchor
                # (r1), not against the eventual quality winner -- hash
                # similarity isn't guaranteed transitive, so a member that
                # matched the anchor isn't necessarily actually close to the
                # winner. Require a direct match before quarantining it as a
                # duplicate of the winner.
                assert item.phash is not None and winner.phash is not None
                phash_match = (item.phash - winner.phash) <= phash_max_distance
                dhash_match = (
                    item.dhash is not None
                    and winner.dhash is not None
                    and (item.dhash - winner.dhash) <= dhash_max_distance
                )
                if phash_match and dhash_match:
                    dropped_near_dup[item.source] = winner.source

    return dropped_near_dup


def original_quality_score(rec: MediaRecord) -> tuple:
    """Rank higher for true originals over compressed WhatsApp copies."""
    not_wa = 0 if rec.is_whatsapp_any else 1
    has_dt = 1 if rec.dt is not None else 0
    has_gps = 1 if rec.gps is not None else 0
    pixels = rec.width * rec.height
    sharpness = rec.blur_score or 0.0
    return (not_wa, has_dt, has_gps, pixels, rec.size_bytes, sharpness)


DEDUP_INDEX_SAVE_EVERY = 50  # Flush dedup_index.json every N newly-archived files
DEDUP_JOURNAL_FILENAME = "dedup_index.journal.jsonl"


GENERATED_OUTPUT_DIR_NAMES = {
    "by_person",
    "_review_sheets",
    "_blur_review",
    "_audit_history",
    "_face_review",
}

# _duplicates_whatsapp/ is never written by a current run (near-duplicates
# are review-only now -- both copies stay on the timeline) but is kept here
# so an older archive's existing folder is still recognized correctly by
# _entry_is_canonical()/the dedup index, rather than silently misclassified
# as canonical on the next run.
QUARANTINE_OUTPUT_DIR_NAMES = {"_quarantine", "_duplicates_whatsapp"}

# Maps a quarantine/review-bucket dest's top-level folder(s) to the routing
# rule that put a file there, so a repeat export of the exact same bytes can
# be recognized as a duplicate of an already-reviewed item in that SAME
# category, instead of silently growing that bucket on every reimport.
# Deliberately keyed by category rather than dest path, so a legacy/
# quarantine match never suppresses what would otherwise be routed as a
# normal canonical import.
_QUARANTINE_SUBDIR_CATEGORIES = {
    "screenshots": "screenshot",
    "whatsapp": "whatsapp_policy",
    "better_than_archived": "better_than_archived",
}


def _dest_review_category(dest_rel: str) -> str | None:
    parts = Path(dest_rel).parts
    if not parts:
        return None
    if parts[0] == "_quarantine" and len(parts) > 1:
        return _QUARANTINE_SUBDIR_CATEGORIES.get(parts[1])
    if parts[0] == "_duplicates_whatsapp":
        # Legacy only -- see QUARANTINE_OUTPUT_DIR_NAMES above.
        return "compressed_dup"
    return None


def _entry_dest_rel(e: dict, output_dir: Path) -> str:
    """Resolve an entry's `dest` to a path relative to `output_dir`, even if
    it was stored as an absolute path by an older version of this tool --
    as long as it still resolves inside `output_dir` (an entry that
    doesn't is already dropped by `_reconcile_entries_with_disk`'s
    containment check before this is ever called)."""
    try:
        return str((output_dir / e["dest"]).resolve().relative_to(output_dir.resolve()))
    except ValueError:
        return e["dest"]


def _entry_is_canonical(e: dict, output_dir: Path) -> bool:
    """Whether a dedup index entry represents a canonical (on-timeline) copy.

    An entry this tool wrote always carries an explicit "canonical" field,
    trusted as-is. A legacy entry written before that field existed (or a
    hand-constructed one, e.g. in a test fixture) has no reliable record of
    that -- its own `dest` path is the only honest source of truth left, so
    a missing field is inferred from whether `dest` sits in a known
    quarantine bucket, rather than blindly defaulting to True: defaulting an
    unknown legacy entry to canonical would let a legacy quarantine-bucket
    match silently suppress a genuine normal reimport of the same bytes.
    """
    if "canonical" in e:
        return bool(e["canonical"])
    return _dest_review_category(_entry_dest_rel(e, output_dir)) is None


def rebuild_dedup_index_from_output(output_dir: Path, logger: logging.Logger) -> list[dict]:
    """Rebuild the dedup index by scanning every media file already sitting
    under `output_dir`, skipping generated/derivative trees
    (`GENERATED_OUTPUT_DIR_NAMES`): `by_person/` (hard links/symlinks
    duplicating content already counted elsewhere), `_review_sheets/`
    (generated contact-sheet mosaics), and `_blur_review/` (sharpened
    derivative copies of an already-indexed original).

    This is the full source of truth the index can always be regenerated
    from, so a missing or corrupt dedup_index.json is self-healing rather
    than a hard failure.
    """
    entries: list[dict] = []
    if not output_dir.exists():
        return entries

    for p in sorted(output_dir.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        if GENERATED_OUTPUT_DIR_NAMES & {part.lower() for part in p.parts}:
            continue
        ext = p.suffix.lower()
        if ext not in ALL_MEDIA_EXTS:
            continue
        try:
            sha = compute_sha256(p)
            size_bytes = p.stat().st_size
        except OSError:
            continue
        is_quarantined = bool(QUARANTINE_OUTPUT_DIR_NAMES & {part.lower() for part in p.parts})
        entry: dict = {
            "sha256": sha,
            "dest": str(p.relative_to(output_dir)),
            "size_bytes": size_bytes,
            "canonical": not is_quarantined,
        }
        if ext in PHOTO_EXTS:
            try:
                with Image.open(p) as im:
                    entry["phash"] = str(imagehash.phash(im))
                    entry["dhash"] = str(imagehash.dhash(im))
                    entry["width"], entry["height"] = im.size
            except Exception:
                pass
        entries.append(entry)

    logger.info("Rebuilt dedup index: %d entries from %s", len(entries), output_dir)
    return entries


def _refuse_symlink(path: Path) -> None:
    """Refuse to open `path` for writing if it is already a symlink.

    open(path, "w") follows a pre-existing symlink and writes through it to
    whatever it points at -- an attacker (or a leftover file from an
    unrelated process) sitting at a well-known output filename could
    otherwise redirect a write to clobber an arbitrary file outside the
    archive. Applies to audit/index/journal output and their atomic-write
    ".tmp" staging files alike.
    """
    if path.is_symlink():
        raise ValueError(f"Refusing to write through a pre-existing symlink: {path}")


def save_dedup_index(index_path: Path, entries: list[dict]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_name(index_path.name + ".tmp")
    _refuse_symlink(tmp_path)
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump({"entries": entries}, f)
    tmp_path.replace(index_path)


def _is_valid_dedup_entry(e: object) -> bool:
    """Structural + content validation for a single dedup index entry.

    Beyond "is this a dict with the right keys", also verifies any
    phash/dhash values are actually parseable hex hashes -- a plausible-
    looking but malformed value (e.g. hand-edited or truncated by a partial
    write) must not be trusted as valid, since it would otherwise crash much
    later wherever it's first used as a hash. Used both for the main index
    and for journal entries: an unvalidated journal entry could otherwise
    silently overwrite a valid rebuilt entry for the same sha256 during the
    merge.
    """
    if not isinstance(e, dict):
        return False
    if not isinstance(e.get("sha256"), str) or not isinstance(e.get("dest"), str):
        return False
    for hash_key in ("phash", "dhash"):
        if hash_key in e:
            try:
                imagehash.hex_to_hash(e[hash_key])
            except Exception:
                return False
    return True


def _valid_dedup_entries(entries: object) -> bool:
    """Structural + content validation for a loaded dedup_index.json."""
    if not isinstance(entries, list):
        return False
    for e in entries:
        if not _is_valid_dedup_entry(e):
            return False
    return True


def _reconcile_entries_with_disk(
    entries: list[dict], output_dir: Path, logger: logging.Logger
) -> tuple[list[dict], int]:
    """Drop entries whose archived file no longer exists, was modified since
    being indexed, or can't be verified.

    A photo can be deleted, overwritten with different bytes, or relocated
    outside this tool after being indexed. Trusting a stale or altered entry
    would make a later reimport of the true original content silently skip
    it as "already archived" even though no genuine, unmodified copy
    actually survives anywhere, so each entry's recorded hash is
    re-verified against the real file on disk rather than just checking
    that something still exists at its path.

    `dest` is resolved relative to the CURRENT `output_dir` (an absolute
    `dest` from an older index still works unchanged, since joining an
    absolute path onto `output_dir` just returns that absolute path) so
    renaming/relocating the whole archive doesn't make every entry look
    "missing" and wipe the entire index.

    An absolute `dest` left over from before entries were stored relative
    to `output_dir` can also point at a file in a DIFFERENT archive
    entirely (e.g. copied from another machine, or a stale entry from
    before the archive was ever moved) -- it may genuinely exist and even
    match the recorded sha256, but it was never actually imported into
    *this* archive, so it must not be trusted to suppress a reimport here.
    """
    kept: list[dict] = []
    dropped = 0
    output_resolved = output_dir.resolve()
    for e in entries:
        dest_path = output_dir / e["dest"]
        try:
            dest_resolved = dest_path.resolve()
        except OSError:
            dropped += 1
            continue
        if dest_resolved != output_resolved and output_resolved not in dest_resolved.parents:
            dropped += 1
            continue
        try:
            if not dest_path.is_file():
                dropped += 1
                continue
            expected_size = e.get("size_bytes")
            if expected_size is not None and dest_path.stat().st_size != expected_size:
                dropped += 1
                continue
            if compute_sha256(dest_path) != e["sha256"]:
                dropped += 1
                continue
        except OSError:
            dropped += 1
            continue
        kept.append(e)
    if dropped:
        logger.warning(
            "Dropped %d dedup index entries whose archived file no longer "
            "exists, was modified, or could not be verified on disk",
            dropped,
        )
    return kept, dropped


def _append_journal_entry(journal_path: Path, entry: dict) -> None:
    """Durably append one archived-file record to the crash journal.

    Written immediately after every successful move (not batched like the
    full dedup_index.json flush), so a crash between a move and the next
    periodic/final index flush still leaves a durable record of it -- the
    next run's load_or_rebuild_dedup_index() consolidates the journal back
    into the index instead of re-importing that file as a "new" duplicate.
    """
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _journal_then_move(
    src: Path, dest: Path, journal_path: Path, entry: dict, logger: logging.Logger, output_dir: Path
) -> bool:
    """Journal the move durably (see `_append_journal_entry`), then perform
    it -- but only if `dest` doesn't unexpectedly already exist.

    `unique_destination()` resolves collisions at *planning* time, against
    files that exist then; something else (a concurrent writer, or any
    other race) can still create a file at that exact path before this
    point. `shutil.move`/`os.rename` would otherwise silently replace it on
    POSIX -- it is not an error to rename onto an existing file. Checked
    both before and after the journal write, since the race could happen
    during that call too. On refusal, the source file is left in place for
    manual review instead of being moved at all;
    a journal entry written for a move that didn't happen is harmless --
    the next run's content-verifying reconciliation will see the mismatched
    (or missing) bytes at `dest` and drop it.

    Also refuses if `dest`'s parent directory is (or sits inside) a
    pre-existing symlink pointing outside `output_dir` -- e.g. a YYYY-MM
    folder replaced with a symlink to somewhere else entirely. A rendered
    folder/filename format is already validated not to contain a path
    separator, but that can't protect against a symlink planted at an
    otherwise perfectly ordinary destination directory name.

    Also refuses if `src`'s current content no longer matches
    `entry["sha256"]` -- the file was scanned, hashed, and planned for this
    exact dest, but could have been edited in place before this point was
    reached. Moving it anyway would commit a dedup index record whose
    sha256 doesn't actually match the bytes that end up at `dest`, letting
    a later genuine duplicate of the ORIGINAL (pre-edit) content silently
    match an entry that no longer represents it.
    """
    try:
        if compute_sha256(src) != entry["sha256"]:
            logger.warning(
                "Refusing to move %s -> %s: source content changed since it "
                "was scanned/hashed. Leaving it in place; it will be "
                "re-evaluated on the next run.",
                src, dest,
            )
            return False
    except OSError:
        logger.warning("Refusing to move %s -> %s: source is no longer readable.", src, dest)
        return False
    output_resolved = output_dir.resolve()
    resolved_parent = dest.parent.resolve()
    if resolved_parent != output_resolved and output_resolved not in resolved_parent.parents:
        logger.warning(
            "Refusing to move %s -> %s: destination directory resolves "
            "outside the archive (%s), likely via a symlink. Leaving the "
            "source file in place for manual review.",
            src, dest, output_dir,
        )
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.warning(
            "Refusing to move %s -> %s: destination unexpectedly already "
            "exists. Leaving the source file in place for manual review.",
            src, dest,
        )
        return False
    _append_journal_entry(journal_path, entry)
    if dest.exists():
        logger.warning(
            "Refusing to move %s -> %s: destination appeared unexpectedly "
            "after the move was planned and journaled. Leaving the source "
            "file in place for manual review.",
            src, dest,
        )
        return False
    shutil.move(str(src), str(dest))
    return True


def _read_journal_entries(journal_path: Path, logger: logging.Logger) -> list[dict]:
    if not journal_path.exists():
        return []
    try:
        text = journal_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # A crash mid-write (or any other corruption) can leave the journal
        # file not even valid UTF-8 -- that must not crash the whole run; an
        # unrecoverable journal just means nothing extra is recovered from
        # it this time.
        logger.warning("Dedup index journal %s is unreadable (%s); ignoring it", journal_path, exc)
        return []
    entries: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except Exception:
            logger.warning("Skipping malformed dedup index journal line: %r", line)
            continue
        if _is_valid_dedup_entry(entry):
            entries.append(entry)
        else:
            logger.warning("Skipping malformed dedup index journal entry: %r", entry)
    return entries


def load_or_rebuild_dedup_index(
    output_dir: Path,
    logger: logging.Logger,
    force_rebuild: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    """Load dedup_index.json, or (re)build it from `output_dir`'s contents if
    it's missing, corrupt, or `force_rebuild` (--rebuild-index) is set.

    Never silently proceeds with an empty/partial index when the archive
    actually has content -- a load failure always triggers a full rebuild
    from disk instead, so a corrupted index can't quietly let duplicates
    back in. Also reconciles against the filesystem (dropping entries whose
    file no longer exists) and recovers any entries recorded in the crash
    journal since the last full flush. In `dry_run`, the correct in-memory
    result is still returned, but nothing is written to disk.
    """
    index_path = output_dir / DEDUP_INDEX_FILENAME
    journal_path = output_dir / DEDUP_JOURNAL_FILENAME

    entries: list[dict] | None = None
    freshly_rebuilt = False

    if not force_rebuild and index_path.exists():
        try:
            with index_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            loaded = data["entries"]
            if not _valid_dedup_entries(loaded):
                raise ValueError("malformed dedup_index.json structure")
            logger.info("Loaded dedup index: %d entries from %s", len(loaded), index_path)
            entries = loaded
        except Exception as exc:
            logger.warning(
                "dedup_index.json missing/unreadable/corrupt (%s); rebuilding it "
                "from %s...", exc, output_dir,
            )
    elif force_rebuild:
        logger.info("Rebuilding dedup index from %s (--rebuild-index)...", output_dir)
    else:
        logger.info("No dedup index found; building one from %s...", output_dir)

    if entries is None:
        entries = rebuild_dedup_index_from_output(output_dir, logger)
        freshly_rebuilt = True

    # A fresh rebuild already reflects the true, current state of every file
    # actually on disk, which supersedes anything recorded in the crash
    # journal -- the journal only records moves since the *last full index
    # flush*, not since a rebuild, so merging it on top of a rebuild could
    # overwrite correct freshly-scanned data with a stale/obsolete journal
    # record for the same sha256. The journal is still cleared below via
    # the freshly_rebuilt flag.
    journal_entries: list[dict] = [] if freshly_rebuilt else _read_journal_entries(journal_path, logger)
    if journal_entries:
        logger.warning(
            "Recovering %d dedup index entries from crash journal %s "
            "(a previous run likely ended before its last full index flush)",
            len(journal_entries),
            journal_path,
        )
        # Appended (keyed by sha256+dest), not keyed by sha256 alone --
        # two entries can legitimately share a sha256 (e.g. a canonical
        # timeline copy and a quarantine copy of the same bytes). Replacing
        # an already-flushed, verified canonical entry with a journal
        # record for a second, possibly-incomplete operation on the same
        # bytes (e.g. an interrupted quarantine attempt whose destination
        # was never actually created) would wrongly lose it, letting a
        # later reimport duplicate it. Each candidate is independently
        # content-verified below instead.
        existing_keys = {(e["sha256"], e.get("dest")) for e in entries}
        for je in journal_entries:
            key = (je["sha256"], je.get("dest"))
            if key not in existing_keys:
                entries.append(je)
                existing_keys.add(key)

    # A file can end up in the archive without ever being recorded in the
    # index at all -- manually copied in, restored from an external backup,
    # etc. -- and a successfully-loaded index has no way to know about it on
    # its own. Recognized from `dest` paths already on record BEFORE
    # reconciliation (a path an entry already named -- even one later
    # dropped for a content/existence mismatch -- is not "unindexed"; only a
    # dest no entry ever named at all is), or a reimport of the exact same
    # content would silently create a duplicate canonical copy alongside it.
    # Skipped when freshly_rebuilt, since that already scanned everything
    # on disk.
    previously_known_dests = {(output_dir / e["dest"]).resolve() for e in entries}

    entries, dropped = _reconcile_entries_with_disk(entries, output_dir, logger)

    added_unindexed = 0
    if not freshly_rebuilt:
        for disk_entry in rebuild_dedup_index_from_output(output_dir, logger):
            if (output_dir / disk_entry["dest"]).resolve() not in previously_known_dests:
                entries.append(disk_entry)
                added_unindexed += 1
        if added_unindexed:
            logger.warning(
                "Found %d archived file(s) not recorded in dedup_index.json "
                "(e.g. manually copied into the archive); adding them so a "
                "reimport of the same content is correctly recognized",
                added_unindexed,
            )

    if not dry_run and (freshly_rebuilt or journal_entries or dropped or added_unindexed):
        save_dedup_index(index_path, entries)
        if journal_path.exists():
            journal_path.unlink()

    return entries


def _paths_overlap(a: Path, b: Path) -> bool:
    """True if `a` and `b` are the same path, or one is nested inside the other."""
    a_r = a.resolve()
    b_r = b.resolve()
    return a_r == b_r or a_r in b_r.parents or b_r in a_r.parents


def dest_filename(
    rec: MediaRecord, filename_format: str, preserve_original_filename: bool = False
) -> str:
    """Destination filename: resolved date/time, replacing the original name
    entirely (e.g. IMG-20250318-WA0000.jpg -> 20250318_WA0000.jpg becomes
    20250318_120000.jpg with the default format). Falls back to the original
    name if no date/time could be resolved at all, or always if
    preserve_original_filename is set in [naming] (collision protection is
    still applied by unique_destination() either way)."""
    if preserve_original_filename or rec.dt is None:
        return rec.source.name
    return rec.dt.strftime(filename_format) + rec.source.suffix.lower()


def unique_destination(dest: Path, planned: set[Path] | None = None) -> Path:
    """Pick a non-colliding destination path.

    `planned` tracks destinations already claimed earlier in this same run
    (including dry-run, where nothing is actually written to disk) so the
    preview matches what --apply will really do instead of only catching
    collisions against files that already exist on disk from a prior run.
    """

    def taken(p: Path) -> bool:
        return p.exists() or (planned is not None and p in planned)

    if not taken(dest):
        if planned is not None:
            planned.add(dest)
        return dest
    stem = dest.stem
    suffix = dest.suffix.lower()
    counter = 1
    while True:
        candidate = dest.with_name(f"{stem}_{counter}{suffix}")
        if not taken(candidate):
            if planned is not None:
                planned.add(candidate)
            return candidate
        counter += 1


def _blur_status_label(rec: MediaRecord, blur_threshold: float) -> str:
    if rec.media_type != "photo" or rec.blur_score is None:
        return "unscored"
    return "blurry" if rec.blur_score < blur_threshold else "sharp"


def _near_dup_pair_metadata(
    counterpart_src: Path,
    records_by_source: dict[Path, MediaRecord],
    archive_entry_by_dest: dict[Path, dict],
) -> tuple[int, int, int, str, str]:
    """Return (width, height, size_bytes, sharpness_label, capture_time_label)
    for a near-duplicate/better-than-archived counterpart, whether it's a
    same-batch record (full metadata available) or an already-archived
    dedup_index entry (no blur score recorded historically)."""
    counterpart_rec = records_by_source.get(counterpart_src)
    if counterpart_rec is not None:
        sharpness = f"{counterpart_rec.blur_score:.1f}" if counterpart_rec.blur_score is not None else "n/a"
        when = counterpart_rec.dt.strftime("%Y-%m-%d %H:%M:%S") if counterpart_rec.dt else "no-date"
        return counterpart_rec.width, counterpart_rec.height, counterpart_rec.size_bytes, sharpness, when

    meta = archive_entry_by_dest.get(counterpart_src, {})
    return meta.get("width", 0), meta.get("height", 0), meta.get("size_bytes", 0), "n/a", "n/a (prior run)"


def _face_count_label(face_count: int | None) -> str:
    """Render a MediaRecord.face_count for audit/sheet text, distinguishing
    "not checked" (face_count is None, the default -- see --detect-faces)
    from "checked, zero found" (face_count == 0). Counted values are an
    approximate Haar estimate, never an exact count."""
    return "faces=not checked" if face_count is None else f"faces={face_count} (estimate)"


def _make_audit_row(
    file_path: Path,
    action: str,
    dest: str = "",
    dt: datetime | None = None,
    date_source: str = "none",
    gps: str | None = None,
    blur_status: str = "unscored",
    blur_score: float | None = None,
    width: int = 0,
    height: int = 0,
    size_bytes: int | None = None,
    detail: str = "",
) -> dict:
    res = f"{width}x{height}" if (width > 0 and height > 0) else ""
    size_kb = f"{size_bytes / 1024.0:.1f}" if size_bytes is not None else ""
    return {
        "file": str(file_path),
        "action": action,
        "dest": dest,
        "date": dt.isoformat() if dt else "",
        "date_source": date_source,
        "gps": gps or "",
        "blur_status": blur_status,
        "blur_score": f"{blur_score:.1f}" if blur_score is not None else "",
        "resolution": res,
        "file_size_kb": size_kb,
        "detail": detail,
    }


def _paste_sheet_thumbnail(
    sheet: Image.Image, draw: ImageDraw.ImageDraw, path: Path, x0: int, y0: int,
    thumb_size: tuple[int, int], font: ImageFont.ImageFont,
) -> None:
    try:
        with Image.open(path) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            im_rgb.thumbnail(thumb_size, Image.Resampling.LANCZOS)
            ox = x0 + (thumb_size[0] - im_rgb.width) // 2
            oy = y0 + (thumb_size[1] - im_rgb.height) // 2
            sheet.paste(im_rgb, (ox, oy))
    except Exception:
        draw.text((x0 + 8, y0 + thumb_size[1] // 2), "[unreadable]", fill=(220, 120, 120), font=font)


def render_contact_sheets(
    buckets: dict[str, list[SheetEntry]],
    sheets_dir: Path,
    logger: logging.Logger,
    max_items_per_bucket: int = 60,
    cols: int = 5,
    thumb_size: tuple[int, int] = (260, 200),
) -> list[Path]:
    """
    Build compact JPEG contact sheets (thumbnail grids with filename + metric captions)
    for each non-empty detection bucket so decisions can be visually reviewed.

    A bucket whose entries carry a second image (SheetEntry.image_path_b --
    currently only the near-duplicate review bucket) is rendered as a
    side-by-side pair per cell instead of a single thumbnail, so both photos
    and their captions can be compared directly.
    """
    cols = max(1, cols)  # a non-positive column count would divide-by-zero below
    sheets_dir.mkdir(parents=True, exist_ok=True)
    written_sheets: list[Path] = []
    font = ImageFont.load_default()

    pad = 12
    caption_h = 46
    header_h = 42
    cell_w = thumb_size[0] + pad
    cell_h = thumb_size[1] + caption_h + pad
    pair_cell_w = thumb_size[0] * 2 + pad * 2

    for bucket_name, entries in buckets.items():
        if not entries:
            continue

        is_pairwise = entries[0].image_path_b is not None
        this_cell_w = pair_cell_w if is_pairwise else cell_w
        effective_cols = max(1, cols // 2) if is_pairwise else cols

        selected = entries[:max_items_per_bucket]
        total_in_bucket = len(entries)
        per_page = max(1, effective_cols * 4)  # 20 tiles per page by default (5x4)
        pages = math.ceil(len(selected) / per_page)

        for page_idx in range(pages):
            chunk = selected[page_idx * per_page : (page_idx + 1) * per_page]
            rows = math.ceil(len(chunk) / effective_cols)
            canvas_w = pad + effective_cols * this_cell_w
            canvas_h = header_h + pad + rows * cell_h

            sheet = Image.new("RGB", (canvas_w, canvas_h), color=(28, 30, 34))
            draw = ImageDraw.Draw(sheet)

            title = (
                f"{bucket_name} | showing {len(selected)}/{total_in_bucket} items "
                f"(page {page_idx + 1}/{pages})"
            )
            draw.text((pad, 14), title, fill=(240, 244, 248), font=font)

            for idx, item in enumerate(chunk):
                r = idx // effective_cols
                c = idx % effective_cols
                x0 = pad + c * this_cell_w
                y0 = header_h + pad + r * cell_h

                draw.rectangle(
                    [x0 - 2, y0 - 2, x0 + this_cell_w - pad + 2, y0 + thumb_size[1] + caption_h],
                    outline=(70, 76, 86),
                    fill=(38, 41, 47),
                )

                _paste_sheet_thumbnail(sheet, draw, item.image_path, x0, y0, thumb_size, font)
                ty = y0 + thumb_size[1] + 4
                for line in item.caption_lines[:3]:
                    draw.text((x0 + 4, ty), line[:38], fill=(220, 226, 234), font=font)
                    ty += 13

                if is_pairwise and item.image_path_b is not None:
                    x1 = x0 + thumb_size[0] + pad
                    _paste_sheet_thumbnail(sheet, draw, item.image_path_b, x1, y0, thumb_size, font)
                    ty = y0 + thumb_size[1] + 4
                    for line in item.caption_lines_b[:3]:
                        draw.text((x1 + 4, ty), line[:38], fill=(220, 226, 234), font=font)
                        ty += 13

            out_name = f"sheet_{bucket_name}_p{page_idx + 1}.jpg"
            out_path = sheets_dir / out_name
            sheet.save(out_path, format="JPEG", quality=88)
            written_sheets.append(out_path)

    logger.info("Generated %d contact sheet(s) in %s", len(written_sheets), sheets_dir)
    return written_sheets


def scan_media(
    source_dirs: list[Path],
    face_cascade: cv2.CascadeClassifier | None,
    logger: logging.Logger,
    detect_faces: bool = False,
) -> tuple[list[MediaRecord], list[dict]]:
    records: list[MediaRecord] = []
    skipped_rows: list[dict] = []

    for idx, root in enumerate(source_dirs, start=1):
        label = f"source {idx}/{len(source_dirs)}"
        if not root.exists():
            logger.warning(
                "Source folder (%s) does not exist, skipping cleanly: %s",
                label,
                root,
            )
            continue

        logger.info("Scanning directory tree (%s): %s", label, root)
        all_paths = sorted(root.rglob("*"))
        total_paths = len(all_paths)
        # rglob("*") walks every filesystem entry, not just files -- counting
        # it directly as "files found" is misleading next to `find -type f`,
        # which excludes subdirectories. Report the breakdown instead of a
        # single ambiguous number. The directory count still contributes to
        # total_paths/step below since the progress loop below walks (and
        # reports progress against) every entry, directories included.
        dir_count = sum(1 for p in all_paths if p.is_dir() and not p.is_symlink())
        step = max(1, min(PROGRESS_EVERY, total_paths // 10)) if total_paths > 0 else PROGRESS_EVERY
        logger.info(
            "Found %d file(s) and %d subdirectory(ies) under %s (progress every %d)",
            total_paths - dir_count, dir_count, root, step,
        )

        for idx, p in enumerate(all_paths, start=1):
            if idx % step == 0 or idx == total_paths:
                logger.info(
                    "Scan progress [%s]: %d/%d entries | kept_candidates=%d | skipped=%d | current=%s",
                    label,
                    idx,
                    total_paths,
                    len(records),
                    len(skipped_rows),
                    p.name,
                )

            if p.is_symlink():
                # A symlinked source file could point anywhere outside the
                # source tree entirely; moving/renaming "it" would actually
                # move the link (or silently follow it, depending on the
                # filesystem op), not a real photo this tool owns a copy of.
                # Never treated as media.
                skipped_rows.append(
                    _make_audit_row(p, action="skip_symlink", detail="refusing to follow or move a symlink")
                )
                continue

            if not p.is_file():
                continue

            name_lower = p.name.lower()
            parts_lower = {part.lower() for part in p.parts}

            if (
                name_lower.startswith(IGNORED_FILE_PREFIXES)
                or name_lower in IGNORED_FILENAMES
                or (parts_lower & IGNORED_DIR_NAMES)
            ):
                skipped_rows.append(
                    _make_audit_row(p, action="skip_ignored", detail="ignored file or directory")
                )
                continue

            ext = p.suffix.lower()
            if ext in PHOTO_EXTS:
                media_type = "photo"
            elif ext in VIDEO_EXTS:
                media_type = "video"
            else:
                skipped_rows.append(
                    _make_audit_row(
                        p,
                        action="skip_non_media",
                        detail=f"non-media extension ({ext or 'none'})",
                    )
                )
                continue

            is_wa_any, is_wa_sent, is_scr = classify_path_and_type(p)
            if is_wa_sent:
                skipped_rows.append(
                    _make_audit_row(
                        p,
                        action="skip_whatsapp_sent",
                        detail="WhatsApp Sent folder",
                    )
                )
                continue

            try:
                size_bytes = p.stat().st_size
                digest = compute_sha256(p)
            except OSError as exc:
                # A single vanished/permission-denied/unreadable file must not
                # abort a multi-hour scan over thousands of real photos.
                logger.warning("Skipping unreadable file (%s): %s", exc, p)
                skipped_rows.append(
                    _make_audit_row(p, action="skip_unreadable", detail=str(exc))
                )
                continue

            exif_dates: list[datetime] = []
            gps: str | None = None
            width = 0
            height = 0
            ph: imagehash.ImageHash | None = None
            dh: imagehash.ImageHash | None = None
            blur_score: float | None = None
            face_count: int | None = None
            face_boxes: list[tuple[int, int, int, int]] | None = None

            if media_type == "photo":
                exif_dates, gps, width, height = extract_exif_metadata(p)
                blur_score, face_count, face_boxes = detect_faces_and_blur(
                    p, face_cascade, logger, count_faces=detect_faces
                )
                fully_decodable = True
                try:
                    with Image.open(p) as im:
                        # A JPEG's dimensions live in a header that appears
                        # before the entropy-coded scan data, so
                        # Image.open(...).size (used by extract_exif_metadata)
                        # can succeed even on a file truncated well before
                        # the end. An explicit .load() forces a full decode
                        # and raises on truncated/corrupt data that the
                        # header-only read missed. Forced False (and restored
                        # after) because
                        # some third-party libraries imported elsewhere in a
                        # long-running process (e.g. face_recognition) flip
                        # this PIL-wide flag to True as a side effect of
                        # their own import, which would silently defeat this
                        # check by making Pillow tolerate the truncation.
                        prev_load_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
                        ImageFile.LOAD_TRUNCATED_IMAGES = False
                        try:
                            im.load()
                        finally:
                            ImageFile.LOAD_TRUNCATED_IMAGES = prev_load_truncated
                        ph = imagehash.phash(im)
                        dh = imagehash.dhash(im)
                except Exception:
                    fully_decodable = False
                    ph = None
                    dh = None

                # width/height stay 0 if even basic Image.open(...).size
                # failed -- i.e. the bytes are readable but no decoder could
                # even parse the header. Combined with fully_decodable above,
                # neither a header-less failure nor a truncated-but-header-
                # readable file is treated as a valid, sortable photo.
                if (width == 0 and height == 0) or not fully_decodable:
                    logger.warning(
                        "Skipping undecodable photo (unsupported/corrupt format): %s", p
                    )
                    skipped_rows.append(
                        _make_audit_row(
                            p,
                            action="skip_undecodable",
                            size_bytes=size_bytes,
                            detail="could not decode image data",
                        )
                    )
                    continue

            dt, date_source, date_conflict = resolve_date(p, exif_dates)

            records.append(
                MediaRecord(
                    source=p,
                    media_type=media_type,
                    dt=dt,
                    date_source=date_source,
                    gps=gps,
                    sha256=digest,
                    phash=ph,
                    dhash=dh,
                    width=width,
                    height=height,
                    size_bytes=size_bytes,
                    is_whatsapp_any=is_wa_any,
                    is_whatsapp_sent=is_wa_sent,
                    is_screenshot=is_scr,
                    blur_score=blur_score,
                    face_count=face_count,
                    face_boxes=face_boxes,
                    date_conflict=date_conflict,
                )
            )

    return records, skipped_rows


def run_pipeline(
    dry_run: bool = True,
    source_dirs: list[Path] | None = None,
    output_dir: Path = Path("."),
    skip_faces: bool = False,
    detect_faces: bool = False,
    contact_sheets: bool = False,
    sheet_max_items: int = 60,
    sheet_cols: int = 5,
    config: ToolkitConfig | None = None,
    rebuild_index: bool = False,
) -> None:
    # A mutable dataclass instance (or list) as a default argument would be
    # created ONCE at function-definition time and shared across every call
    # that omits it -- if anything ever mutated it in place, that would leak
    # into unrelated calls. Build fresh instances per call instead.
    if config is None:
        config = ToolkitConfig()
    if source_dirs is None:
        source_dirs = [Path(".")]
    # A config built/mutated directly in Python (not via load_config) must
    # not bypass the naming-format path-escape guard: a directly-set
    # folder_format=".." or one whose rendered value contains a separator
    # (e.g. "%D" on Linux) must still be rejected here.
    validate_naming_config(config.naming)
    start_ts = time.monotonic()
    logger, log_path = setup_logging(dry_run=dry_run, output_dir=output_dir)

    logger.info(
        "Starting organize_media v%s (dry_run=%s, skip_faces=%s, detect_faces=%s, "
        "contact_sheets=%s)",
        VERSION,
        dry_run,
        skip_faces,
        detect_faces,
        contact_sheets,
    )
    for idx, src in enumerate(source_dirs, start=1):
        logger.info("Source dir %d/%d : %s", idx, len(source_dirs), src)
    logger.info("Output target : %s", output_dir)
    logger.info("Run log file  : %s", log_path)

    for idx, src in enumerate(source_dirs, start=1):
        if _paths_overlap(src, output_dir):
            logger.error(
                "--source-dir #%d (%s) and --output-dir (%s) are the same path "
                "or nested inside each other. Re-scanning the output tree as "
                "input would treat already-organized files as brand new and "
                "progressively rename/reshuffle your whole archive. Refusing "
                "to run -- use a separate, disjoint folder for --source-dir #%d.",
                idx, src, output_dir, idx,
            )
            raise SystemExit(2)

    for i in range(len(source_dirs)):
        for j in range(i + 1, len(source_dirs)):
            if _paths_overlap(source_dirs[i], source_dirs[j]):
                logger.error(
                    "--source-dir #%d (%s) and --source-dir #%d (%s) are the "
                    "same path or nested inside each other, which would scan "
                    "the same files twice under two different sources. "
                    "Refusing to run -- use disjoint folders.",
                    i + 1, source_dirs[i], j + 1, source_dirs[j],
                )
                raise SystemExit(2)

    if skip_faces:
        logger.info(
            "Stage 1/4: Skipping Haar face cascade entirely (--skip-faces enabled) -- "
            "no face count, no face-aware masking during blur-review sharpening."
        )
        face_cascade = None
    else:
        logger.info("Stage 1/4: Loading Haar face cascade...")
        face_cascade = get_face_cascade(logger)
        if face_cascade is None:
            logger.warning("Stage 1/4: Proceeding without face detection (cascade unavailable).")

    logger.info(
        "Stage 2/4: Scanning media files, hashing, metadata, blur score%s...",
        " & approximate face counts (--detect-faces)" if detect_faces else "",
    )
    records, log_rows = scan_media(source_dirs, face_cascade, logger, detect_faces=detect_faces)
    logger.info(
        "Stage 2/4 complete: %d kept-candidates, %d pre-skip entries",
        len(records),
        len(log_rows),
    )

    # Load (or self-heal) the index of everything already organized in a
    # previous run, so re-importing overlapping/re-exported source material
    # is checked against the whole archive, not just within this run.
    archive_entries = load_or_rebuild_dedup_index(
        output_dir, logger, force_rebuild=rebuild_index, dry_run=dry_run
    )
    # Only a canonical (on-timeline) archived copy may suppress a reimport
    # via skip_already_in_archive -- a quarantined/review-bucket copy of the
    # same bytes is not a trustworthy stand-in for a real timeline copy.
    archive_sha_to_dest: dict[str, str] = {
        e["sha256"]: e["dest"] for e in archive_entries if _entry_is_canonical(e, output_dir)
    }
    archive_photo_hashes: list[tuple[imagehash.ImageHash, imagehash.ImageHash, Path, int, int]] = [
        (
            imagehash.hex_to_hash(e["phash"]),
            imagehash.hex_to_hash(e["dhash"]),
            output_dir / e["dest"],
            e.get("width", 0) * e.get("height", 0),
            e.get("size_bytes", 0),
        )
        for e in archive_entries
        # Matching a near-duplicate against a quarantined/review-bucket
        # archive copy is just as untrustworthy as the exact-match case
        # above -- it is not a real timeline copy to defer to.
        if "phash" in e and "dhash" in e and _entry_is_canonical(e, output_dir)
    ]
    # A repeat export of the exact same bytes that already sit in a
    # quarantine/review bucket must not grow that bucket indefinitely with
    # another copy -- grouped by category so this never suppresses what
    # would otherwise be a normal canonical import.
    archive_sha_by_review_category: dict[str, dict[str, str]] = {}
    for e in archive_entries:
        dest_rel = _entry_dest_rel(e, output_dir)
        category = _dest_review_category(dest_rel)
        if category:
            archive_sha_by_review_category.setdefault(category, {})[e["sha256"]] = dest_rel

    # 1. Exact byte-for-byte deduplication (SHA-256), against both this run's
    #    own candidates and everything already in the archive. Among several
    #    exact-duplicate copies in the same batch, the "winner" kept for
    #    routing is chosen by quality/screenshot-awareness, not simply
    #    whichever sorts first by path.
    logger.info("Stage 3a/4: Running exact SHA-256 deduplication across %d candidates...", len(records))
    after_archive_check: list[MediaRecord] = []
    by_sha: dict[str, list[MediaRecord]] = {}
    already_in_archive = 0
    for rec in records:
        if rec.sha256 in archive_sha_to_dest:
            already_in_archive += 1
            log_rows.append(
                _make_audit_row(
                    rec.source,
                    action="skip_already_in_archive",
                    dt=rec.dt,
                    date_source=rec.date_source,
                    gps=rec.gps,
                    blur_status=_blur_status_label(rec, config.blur.threshold),
                    blur_score=rec.blur_score,
                    width=rec.width,
                    height=rec.height,
                    size_bytes=rec.size_bytes,
                    detail=f"sha256 matches already-organized file: {archive_sha_to_dest[rec.sha256]}",
                )
            )
        else:
            after_archive_check.append(rec)
            by_sha.setdefault(rec.sha256, []).append(rec)

    def _exact_dup_rank(rec: MediaRecord) -> tuple:
        # Prefer a non-screenshot copy over a screenshot of the same bytes,
        # then fall back to the usual quality ranking.
        return (0 if rec.is_screenshot else 1, *original_quality_score(rec))

    exact_dup_winners: dict[str, MediaRecord] = {
        sha: max(group, key=_exact_dup_rank) for sha, group in by_sha.items()
    }

    after_exact: list[MediaRecord] = []
    exact_dups = 0
    for rec in after_archive_check:
        winner = exact_dup_winners[rec.sha256]
        if rec.source == winner.source:
            after_exact.append(rec)
        else:
            exact_dups += 1
            log_rows.append(
                _make_audit_row(
                    rec.source,
                    action="skip_exact_duplicate",
                    dt=rec.dt,
                    date_source=rec.date_source,
                    gps=rec.gps,
                    blur_status=_blur_status_label(rec, config.blur.threshold),
                    blur_score=rec.blur_score,
                    width=rec.width,
                    height=rec.height,
                    size_bytes=rec.size_bytes,
                    detail=f"sha256={rec.sha256[:12]}; kept={winner.source}",
                )
            )
    logger.info(
        "Stage 3a/4 complete: %d exact duplicates skipped, %d already in archive, "
        "%d unique items remaining",
        exact_dups,
        already_in_archive,
        len(after_exact),
    )

    # Looked up when building the near-duplicate review sheet/audit detail
    # below -- not used for any routing decision.
    records_by_source: dict[Path, MediaRecord] = {r.source: r for r in after_exact}
    archive_entry_by_dest: dict[Path, dict] = {output_dir / e["dest"]: e for e in archive_entries}

    # 2. Near-duplicate grouping via pHash+dHash (prefer original over compressed WhatsApp copy)
    photos_with_hash = [
        r for r in after_exact if r.media_type == "photo" and r.phash is not None
    ]
    logger.info("Stage 3b/4: Checking near-duplicates via pHash on %d hashed photos...", len(photos_with_hash))
    dropped_near_dup = find_near_duplicate_clusters(
        photos_with_hash,
        phash_max_distance=config.dedup.phash_max_distance,
        dhash_max_distance=config.dedup.dhash_max_distance,
    )
    # Hamming distances for display only (near-duplicate review is now
    # advisory -- see below), recomputed cheaply from the already-computed
    # hashes rather than threaded through find_near_duplicate_clusters's
    # tested return type.
    near_dup_distance: dict[Path, tuple[int | None, int | None]] = {}
    for dropped_src, kept_src in dropped_near_dup.items():
        dropped_rec = records_by_source.get(dropped_src)
        kept_rec = records_by_source.get(kept_src)
        if dropped_rec is None or kept_rec is None:
            continue
        pd = dropped_rec.phash - kept_rec.phash if dropped_rec.phash is not None and kept_rec.phash is not None else None
        dd = dropped_rec.dhash - kept_rec.dhash if dropped_rec.dhash is not None and kept_rec.dhash is not None else None
        near_dup_distance[dropped_src] = (pd, dd)

    # Also check against the archive itself (no date pre-filtering needed here
    # -- a batch-vs-archive comparison is cheap enough even without bucketing).
    # An archived file is never auto-replaced here even when the incoming
    # copy looks better -- that's flagged into better_than_archive, advisory
    # only, same as a within-batch/cross-batch near-duplicate: the incoming
    # copy is sorted onto the timeline normally too, with a note suggesting
    # it (not the archived copy) as the likely preferred one.
    archive_near_dups = 0
    better_than_archive: dict[Path, Path] = {}
    if archive_photo_hashes:
        for rec in photos_with_hash:
            if rec.source in dropped_near_dup:
                continue
            for arch_phash, arch_dhash, arch_dest, arch_pixels, arch_size in archive_photo_hashes:
                try:
                    phash_match = (rec.phash - arch_phash) <= config.dedup.phash_max_distance
                    dhash_match = (
                        rec.dhash is not None
                        and (rec.dhash - arch_dhash) <= config.dedup.dhash_max_distance
                    )
                except TypeError:
                    # imagehash.hex_to_hash() accepts any square hex-encoded
                    # hash (e.g. a hand-edited/legacy 4x4 value), but
                    # subtracting two hashes of different shapes raises --
                    # must not crash the whole run over one unusable legacy
                    # entry.
                    continue
                if phash_match and dhash_match:
                    incoming_quality = (rec.width * rec.height, rec.size_bytes)
                    archive_quality = (arch_pixels, arch_size)
                    pd = rec.phash - arch_phash
                    dd = (rec.dhash - arch_dhash) if rec.dhash is not None else None
                    if incoming_quality > archive_quality:
                        better_than_archive[rec.source] = arch_dest
                    else:
                        dropped_near_dup[rec.source] = arch_dest
                        archive_near_dups += 1
                    near_dup_distance[rec.source] = (pd, dd)
                    break

    logger.info(
        "Stage 3b/4 complete: %d near-duplicate/compressed copies flagged "
        "(%d of them already-archived photos), %d flagged as possibly better "
        "than an already-archived copy (advisory, both stay on the timeline)",
        len(dropped_near_dup),
        archive_near_dups,
        len(better_than_archive),
    )

    # 3. Route files, collect summary counters & optional contact-sheet entries
    logger.info(
        "Stage 4/4: %s %d items into YYYY-MM / quarantine / blur review...",
        "Planning (dry-run)" if dry_run else "Moving",
        len(after_exact),
    )

    # Open the audit CSV now and flush a row immediately after every move so that
    # if --apply is killed partway through, the CSV still records every file that
    # was actually moved (and where), instead of only being written at the very end.
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "pipeline_audit.csv"
    _refuse_symlink(audit_path)
    if audit_path.exists():
        # pipeline_audit.csv always reflects only the run that just finished
        # writing it -- without this, starting a new run silently discards
        # the previous run's entire audit trail. Archive it (keyed by its own
        # mtime, i.e. when that prior run finished) instead of losing it.
        history_dir = output_dir / "_audit_history"
        _refuse_symlink(history_dir)
        history_dir.mkdir(parents=True, exist_ok=True)
        prev_stamp = datetime.fromtimestamp(audit_path.stat().st_mtime).strftime(
            "%Y%m%d_%H%M%S"
        )
        # Two runs can finish within the same clock second, so the mtime-based
        # stamp alone isn't guaranteed unique -- reuse the same disambiguating
        # suffix as destination filenames (_1, _2, ...) rather than silently
        # skipping the archive (and losing that run's report) on a collision.
        archived_path = unique_destination(history_dir / f"pipeline_audit_{prev_stamp}.csv")
        _refuse_symlink(archived_path)
        shutil.move(str(audit_path), str(archived_path))
    audit_file = audit_path.open("w", newline="", encoding="utf-8")
    audit_writer = csv.DictWriter(audit_file, fieldnames=AUDIT_FIELDNAMES)
    audit_writer.writeheader()
    audit_row_count = 0
    for row in log_rows:
        audit_writer.writerow(row)
        audit_row_count += 1
    audit_file.flush()

    planned_destinations: set[Path] = set()
    # Every record's resolved dest, keyed by its source -- looked up after
    # the loop to resolve a near-duplicate review entry's "preferred copy"
    # thumbnail to its final (apply-mode) location, since that counterpart
    # may not have been routed yet at the point its sibling's entry is built.
    dest_by_source: dict[Path, Path] = {}
    people_index_rows: list[dict] = []
    sorted_ym_count = 0
    quarantine_count = 0
    blur_count = 0
    dedup_index_dirty_count = 0
    dedup_index_path = output_dir / DEDUP_INDEX_FILENAME
    dedup_journal_path = output_dir / DEDUP_JOURNAL_FILENAME

    ym_counter: Counter[str] = Counter()
    date_source_counter: Counter[str] = Counter()
    action_counter: Counter[str] = Counter()

    sheet_buckets: dict[str, list[SheetEntry]] = {
        "blurry": [],
        "near_duplicates": [],
        "quarantine": [],
        "faces": [],
        "mtime_dates": [],
    }

    total_after_exact = len(after_exact)
    for idx, rec in enumerate(after_exact, start=1):
        if idx % PROGRESS_EVERY == 0 or idx == total_after_exact:
            logger.info(
                "Routing progress: %d/%d items | sorted_ym=%d | quarantined=%d | blurry=%d",
                idx,
                total_after_exact,
                sorted_ym_count,
                quarantine_count,
                blur_count,
            )

        blur_status = _blur_status_label(rec, config.blur.threshold)

        if rec.is_screenshot:
            prospective_category = "screenshot"
        elif config.whatsapp.quarantine_policy == "always" and rec.is_whatsapp_any:
            prospective_category = "whatsapp_policy"
        else:
            prospective_category = None
        repeat_dest = (
            archive_sha_by_review_category.get(prospective_category, {}).get(rec.sha256)
            if prospective_category is not None
            else None
        )

        if repeat_dest is not None:
            dest = output_dir / repeat_dest
            action = "skip_already_in_archive"
            detail = f"sha256 matches already-{prospective_category} file: {repeat_dest}"
        elif rec.is_screenshot:
            # Note: WhatsApp-origin photos are NOT blanket-quarantined here unless
            # config.whatsapp.quarantine_policy == "always" (see below). By default
            # ("duplicate_only"), a WhatsApp copy only ends up in quarantine if it's
            # an actual (exact/near) duplicate of something else, via the
            # dropped_near_dup/exact-duplicate checks above; a unique WhatsApp photo
            # with no original elsewhere is a real family photo and is sorted into
            # its YYYY-MM folder like any other.
            dest = unique_destination(
                output_dir / "_quarantine/screenshots" / dest_filename(rec, config.naming.filename_format, config.naming.preserve_original_filename),
                planned_destinations,
            )
            action = "quarantine"
            detail = "screenshot"
            quarantine_count += 1
            if contact_sheets and rec.media_type == "photo":
                sheet_buckets["quarantine"].append(
                    SheetEntry(
                        image_path=dest if not dry_run else rec.source,
                        caption_lines=[
                            rec.source.name,
                            f"reason: {detail}",
                            f"{rec.dt.strftime('%Y-%m-%d') if rec.dt else 'no-date'} ({rec.date_source})",
                        ],
                    )
                )
        elif config.whatsapp.quarantine_policy == "always" and rec.is_whatsapp_any:
            dest = unique_destination(
                output_dir / "_quarantine/whatsapp" / dest_filename(rec, config.naming.filename_format, config.naming.preserve_original_filename),
                planned_destinations,
            )
            action = "quarantine_whatsapp_policy"
            detail = "whatsapp (quarantine_policy=always)"
            quarantine_count += 1
            if contact_sheets and rec.media_type == "photo":
                sheet_buckets["quarantine"].append(
                    SheetEntry(
                        image_path=dest if not dry_run else rec.source,
                        caption_lines=[
                            rec.source.name,
                            f"reason: {detail}",
                            f"{rec.dt.strftime('%Y-%m-%d') if rec.dt else 'no-date'} ({rec.date_source})",
                        ],
                    )
                )
        else:
            ym = rec.dt.strftime(config.naming.folder_format) if rec.dt else "unknown-date"
            dest = unique_destination(
                output_dir / ym / dest_filename(rec, config.naming.filename_format, config.naming.preserve_original_filename),
                planned_destinations,
            )
            action = "sort_ym"
            detail = f"media_type={rec.media_type}"
            sorted_ym_count += 1
            ym_counter[ym] += 1

            # Near-duplicate review (including "looks better than an
            # already-archived copy") is advisory only: the finding and a
            # suggested (never auto-applied) preferred copy are recorded
            # here in `detail`, separately from `action` above -- every
            # photo stays on the normal timeline either way, and an
            # already-archived copy is never auto-replaced.
            counterpart_src: Path | None = None
            rec_is_suggested_preferred = False
            if rec.source in dropped_near_dup:
                counterpart_src = dropped_near_dup[rec.source]
            elif rec.source in better_than_archive:
                counterpart_src = better_than_archive[rec.source]
                rec_is_suggested_preferred = True

            if counterpart_src is not None:
                phash_dist, dhash_dist = near_dup_distance.get(rec.source, (None, None))
                cp_width, cp_height, cp_size_bytes, cp_sharpness, cp_when = _near_dup_pair_metadata(
                    counterpart_src, records_by_source, archive_entry_by_dest
                )
                pd_label = phash_dist if phash_dist is not None else "n/a"
                dd_label = dhash_dist if dhash_dist is not None else "n/a"
                if rec_is_suggested_preferred:
                    detail += (
                        f"; near_duplicate_of={counterpart_src} (review-only; this "
                        f"incoming copy suggested as the preferred copy over "
                        f"already-archived {counterpart_src.name} -- advisory only, "
                        f"archived copy left untouched; phash_dist={pd_label}, "
                        f"dhash_dist={dd_label})"
                    )
                else:
                    detail += (
                        f"; near_duplicate_of={counterpart_src} (review-only, kept on "
                        f"timeline; {counterpart_src.name} suggested as preferred copy "
                        f"-- advisory only; phash_dist={pd_label}, dhash_dist={dd_label})"
                    )
                if contact_sheets and rec.media_type == "photo":
                    rec_when = rec.dt.strftime("%Y-%m-%d %H:%M:%S") if rec.dt else "no-date"
                    rec_tag = "[preferred?] " if rec_is_suggested_preferred else ""
                    cp_tag = "" if rec_is_suggested_preferred else "[preferred?] "
                    sheet_buckets["near_duplicates"].append(
                        SheetEntry(
                            image_path=dest if not dry_run else rec.source,
                            caption_lines=[
                                f"{rec_tag}{rec.source.name}",
                                rec_when,
                                f"{rec.width}x{rec.height} | {rec.size_bytes // 1024}KB"
                                + (f" | blur={rec.blur_score:.1f}" if rec.blur_score is not None else ""),
                            ],
                            # Same-batch counterparts haven't necessarily been
                            # routed yet at this point in the loop -- resolved
                            # to the final dest (if any) in a pass right after
                            # the loop, once every dest is known.
                            image_path_b=counterpart_src,
                            caption_lines_b=[
                                f"{cp_tag}{counterpart_src.name}",
                                cp_when,
                                f"{cp_width}x{cp_height} | {cp_size_bytes // 1024}KB | sharp={cp_sharpness}",
                            ],
                        )
                    )

        dest_by_source[rec.source] = dest
        action_counter[action] += 1
        date_source_counter[rec.date_source] += 1

        if contact_sheets and rec.media_type == "photo" and rec.date_source == "mtime":
            sheet_buckets["mtime_dates"].append(
                SheetEntry(
                    image_path=dest if not dry_run else rec.source,
                    caption_lines=[
                        rec.source.name,
                        f"mtime -> {rec.dt.strftime('%Y-%m-%d') if rec.dt else 'none'}",
                        f"action: {action}",
                    ],
                )
            )

        blur_flag = ""
        sharpened_saved = False
        moved = False

        # Record this file in the dedup index so a future run (even on
        # overlapping/re-imported source material) recognizes it as already
        # archived instead of re-sorting or duplicating it. Built up front,
        # before the move, so it's available to journal durably BEFORE the
        # risky filesystem operation runs rather than after -- a crash or
        # interrupt landing anywhere from immediately after a successful
        # move through the optional sharpening step must not leave the move
        # with no durable record at all -- journaling only after the move
        # returned would leave exactly that gap.
        new_index_entry: dict = {
            "sha256": rec.sha256,
            "dest": str(dest.relative_to(output_dir)),
            "size_bytes": rec.size_bytes,
            # Only a file actually placed on the YYYY-MM timeline is a
            # canonical copy a future reimport may be safely suppressed
            # against. A file routed into a quarantine/review bucket is not
            # -- if the real timeline copy doesn't exist, a later reimport of
            # the true original must not be silently skipped just because
            # its bytes already sit in quarantine.
            "canonical": action == "sort_ym",
        }
        if rec.phash is not None and rec.dhash is not None:
            new_index_entry["phash"] = str(rec.phash)
            new_index_entry["dhash"] = str(rec.dhash)
            new_index_entry["width"] = rec.width
            new_index_entry["height"] = rec.height

        if (
            action == "sort_ym"
            and rec.media_type == "photo"
            and rec.blur_score is not None
            and rec.blur_score < config.blur.threshold
        ):
            blur_flag = "blurry"
            blur_count += 1
            if contact_sheets:
                sheet_buckets["blurry"].append(
                    SheetEntry(
                        image_path=dest if not dry_run else rec.source,
                        sort_key=rec.blur_score,
                        caption_lines=[
                            rec.source.name,
                            f"blur={rec.blur_score:.1f} (<{config.blur.threshold:.0f})",
                            f"{_face_count_label(rec.face_count)} | {rec.width}x{rec.height}",
                        ],
                    )
                )
            review_dest = unique_destination(output_dir / "_blur_review" / dest.name, planned_destinations)
            if not dry_run:
                moved = _journal_then_move(rec.source, dest, dedup_journal_path, new_index_entry, logger, output_dir)
                if not moved:
                    action = "conflict_destination_exists"
                else:
                    try:
                        sharpened_saved = gentle_face_aware_sharpen_if_improved(
                            dest, review_dest, face_cascade, config.blur.min_sharp_gain_ratio,
                            cached_faces=rec.face_boxes,
                        )
                    except Exception as exc:
                        # Sharpening is a best-effort enhancement; the move above
                        # already succeeded, and that must not be lost or leave
                        # the whole run aborted just because this optional step
                        # failed.
                        logger.warning("Sharpening failed for %s (%s); keeping original only", dest, exc)
                        sharpened_saved = False
        elif not dry_run and action != "skip_already_in_archive":
            moved = _journal_then_move(rec.source, dest, dedup_journal_path, new_index_entry, logger, output_dir)
            if not moved:
                action = "conflict_destination_exists"

        if moved:
            archive_entries.append(new_index_entry)
            dedup_index_dirty_count += 1
            if dedup_index_dirty_count % DEDUP_INDEX_SAVE_EVERY == 0:
                save_dedup_index(dedup_index_path, archive_entries)

        # rec.face_count is only an int (never None) when --detect-faces ran
        # Haar on this photo -- an approximate estimate, not an exact count
        # (see _face_count_label and the people_index_todo.csv note below).
        if action == "sort_ym" and rec.media_type == "photo" and rec.face_count:
            people_index_rows.append({
                "person": "",
                "face_count": rec.face_count,
                "photo_path": str(dest),
                "date": rec.dt.isoformat() if rec.dt else "",
                "gps": rec.gps or "",
            })
            if contact_sheets:
                sheet_buckets["faces"].append(
                    SheetEntry(
                        image_path=dest if not dry_run else rec.source,
                        sort_key=-float(rec.face_count),
                        caption_lines=[
                            rec.source.name,
                            f"{_face_count_label(rec.face_count)} | blur={rec.blur_score:.1f}" if rec.blur_score else _face_count_label(rec.face_count),
                            f"{rec.dt.strftime('%Y-%m-%d') if rec.dt else 'no-date'}",
                        ],
                    )
                )

        if rec.date_conflict is not None:
            detail += f"; date_conflict={rec.date_conflict}"

        audit_writer.writerow(
            _make_audit_row(
                rec.source,
                action=action,
                dest=str(dest),
                dt=rec.dt,
                date_source=rec.date_source,
                gps=rec.gps,
                blur_status=blur_status,
                blur_score=rec.blur_score,
                width=rec.width,
                height=rec.height,
                size_bytes=rec.size_bytes,
                detail=f"{detail}; blur={blur_flag or blur_status}; sharpened={sharpened_saved}; {_face_count_label(rec.face_count)}",
            )
        )
        audit_row_count += 1
        # Flush after every row (not just at the end) so a killed/crashed --apply run
        # still leaves an accurate record of every file moved up to that point.
        audit_file.flush()

    audit_file.close()
    logger.info("Wrote audit CSV report (%d rows): %s", audit_row_count, audit_path)

    if not dry_run:
        # A same-batch near-duplicate/better-than-archived counterpart may
        # not have been routed yet (and so its final dest unknown) at the
        # point its sibling's `detail` text and review-sheet entry were
        # written above, referencing it by its (now-moved-away) source path
        # instead -- every dest is known now that the full loop has
        # finished, so both the audit text and sheet entries are patched up
        # to point at a path that still exists, keeping both photos in a
        # pair unambiguously locatable after --apply. An archive-side
        # counterpart is already an absolute dest path and is left as-is
        # (dest_by_source has no entry for it, so .get() below is a no-op).
        #
        # The set of counterpart paths that might need resolving is known
        # structurally (every value in dropped_near_dup/better_than_archive),
        # so each reference is replaced via an exact literal substring match
        # rather than a regex re-derived from the written text -- a regex
        # anchored on "not ( or )" breaks on any path containing parentheses.
        # The rewritten text is written to a temp file and swapped into place
        # with os.replace() (atomic on both POSIX and Windows), so a crash
        # or interruption never leaves a truncated/half-written audit CSV --
        # readers always see either the pre-patch or fully-patched version.
        same_batch_counterparts = set(dropped_near_dup.values()) | set(better_than_archive.values())
        audit_text = audit_path.read_text(encoding="utf-8")
        for counterpart_src in same_batch_counterparts:
            resolved = dest_by_source.get(counterpart_src)
            if resolved is not None:
                audit_text = audit_text.replace(
                    f"near_duplicate_of={counterpart_src} (",
                    f"near_duplicate_of={resolved} (",
                )
        # Exclusively create a fresh staging file in the same directory. A
        # predictable .tmp filename could already be a hard link or symlink
        # to an original photo, or belong to an unrelated application.
        tmp_audit_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="",
                dir=audit_path.parent, prefix=".pipeline_audit-",
                suffix=".tmp", delete=False,
            ) as tmp_audit:
                tmp_audit_path = Path(tmp_audit.name)
                tmp_audit.write(audit_text)
                tmp_audit.flush()
                os.fsync(tmp_audit.fileno())
            os.replace(tmp_audit_path, audit_path)
        finally:
            if tmp_audit_path is not None:
                tmp_audit_path.unlink(missing_ok=True)

        for entry in sheet_buckets["near_duplicates"]:
            if entry.image_path_b is not None:
                entry.image_path_b = dest_by_source.get(entry.image_path_b, entry.image_path_b)

    if not dry_run and dedup_index_dirty_count > 0:
        save_dedup_index(dedup_index_path, archive_entries)
        if dedup_journal_path.exists():
            dedup_journal_path.unlink()
        logger.info(
            "Updated dedup index: %d total entries (%d added this run): %s",
            len(archive_entries),
            dedup_index_dirty_count,
            dedup_index_path,
        )

    if not dry_run and detect_faces:
        # Only written when this run actually attempted face counting --
        # people_index_rows is otherwise always empty (face_count is never
        # set without --detect-faces), and overwriting a previous
        # --detect-faces run's richer starter list with an empty one here
        # would silently discard that information for no benefit.
        people_path = output_dir / "people_index_todo.csv"
        with people_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["person", "face_count", "photo_path", "date", "gps"]
            )
            writer.writeheader()
            writer.writerows(people_index_rows)
        logger.info("Wrote people index starter (%d rows): %s", len(people_index_rows), people_path)
    elif not dry_run:
        logger.info(
            "Skipped people_index_todo.csv (no --detect-faces this run) -- "
            "any existing file from a previous --detect-faces run is left untouched."
        )

    if contact_sheets:
        sheet_buckets["blurry"].sort(key=lambda e: e.sort_key)
        sheet_buckets["faces"].sort(key=lambda e: e.sort_key)
        render_contact_sheets(
            buckets=sheet_buckets,
            sheets_dir=output_dir / "_review_sheets",
            logger=logger,
            max_items_per_bucket=sheet_max_items,
            cols=sheet_cols,
        )

    # Summary breakdowns for quick inspection
    logger.info("Summary — Actions     : %s", dict(sorted(action_counter.items())))
    logger.info("Summary — Date sources: %s", dict(sorted(date_source_counter.items())))
    if ym_counter:
        top_ym = ", ".join(f"{k}:{v}" for k, v in sorted(ym_counter.items()))
        logger.info("Summary — YYYY-MM plan: %s", top_ym)

    elapsed = time.monotonic() - start_ts
    logger.info(
        "Finished in %.1fs | dry_run=%s | scanned=%d kept-candidates | "
        "sorted_ym=%d | quarantined=%d | blurry=%d | logged=%d rows | "
        "face_photos=%d | audit_csv=%s | log_file=%s",
        elapsed,
        dry_run,
        len(records),
        sorted_ym_count,
        quarantine_count,
        blur_count,
        audit_row_count,
        len(people_index_rows),
        audit_path,
        log_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize photos and videos by YYYY-MM.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    parser.add_argument(
        "--source-dir",
        dest="source_dirs",
        metavar="DIR",
        type=Path,
        action="append",
        required=True,
        help="A folder to scan for photos and/or videos (both are detected by "
        "extension regardless of which --source-dir they're under). Repeat "
        "this flag to scan multiple folders in one run, e.g. "
        "--source-dir a --source-dir b.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output folder for organized media and CSVs. Must not be the same "
        "as (or nested inside/around) any --source-dir, and no two --source-dir "
        "folders may overlap each other either.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML file overriding tuning/policy defaults "
        "(see organizer_config.example.toml). Omit to use built-in defaults.",
    )
    parser.add_argument(
        "--skip-faces",
        action="store_true",
        help="Disable Haar face detection entirely: no --detect-faces counting "
        "and no face-aware masking during optional blur-review sharpening "
        "(sharpening itself still runs, just without any face masking). Use "
        "for faster test runs when neither is needed.",
    )
    parser.add_argument(
        "--detect-faces",
        action="store_true",
        help="Run Haar face detection during scan to populate an approximate "
        "(not exact) face count per photo, feeding people_index_todo.csv and "
        "the faces/ review sheet. Off by default: a pilot run measured Haar "
        "at only 7/26 correct counts against hand-counted photos (dlib, used "
        "independently by build_people_index.py, got 17/26) while adding "
        "roughly a fifth to per-photo scan time. Ignored if --skip-faces is "
        "also set.",
    )
    parser.add_argument(
        "--contact-sheets",
        action="store_true",
        help="Generate JPEG thumbnail contact sheets per detection bucket in <output-dir>/_review_sheets.",
    )
    parser.add_argument(
        "--sheet-max-items",
        type=int,
        default=60,
        help="Max thumbnails per detection bucket when --contact-sheets is used (default: 60).",
    )
    parser.add_argument(
        "--sheet-cols",
        type=int,
        default=5,
        help="Number of thumbnail columns per contact sheet page (default: 5).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually move files, and (with --detect-faces) write "
        "people_index_todo.csv (default is dry-run).",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force a full rebuild of dedup_index.json from --output-dir's current "
        "contents before running (normally only needed if you've manually moved/"
        "deleted things under --output-dir outside this script).",
    )
    args = parser.parse_args()
    run_pipeline(
        dry_run=not args.apply,
        source_dirs=args.source_dirs,
        output_dir=args.output_dir,
        skip_faces=args.skip_faces,
        detect_faces=args.detect_faces,
        contact_sheets=args.contact_sheets,
        sheet_max_items=args.sheet_max_items,
        sheet_cols=args.sheet_cols,
        config=load_config(args.config),
        rebuild_index=args.rebuild_index,
    )


if __name__ == "__main__":
    main()
