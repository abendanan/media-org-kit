#!/usr/bin/env python3
"""
File: config.py

Shared, optional policy/tuning configuration for organize_media.py and
build_people_index.py, loaded from a TOML file and merged over built-in
defaults. The toolkit runs with zero configuration out of the box; a config
file only needs to list the values you want to change from the defaults
shown in organizer_config.example.toml.

Paths (--source-dir, --output-dir, --organized-dir) are deliberately NOT
part of this file: they describe *this run*, not reusable policy, so they
always stay as plain CLI flags.

Precedence: CLI flag (when one exists for a value) > config file > built-in
default below.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

# Single source of truth for the toolkit version, shared by organize_media.py
# and build_people_index.py so both scripts always report the same number.
# See CHANGELOG.md for release history.
VERSION = "1.0.0"


@dataclass
class DedupConfig:
    phash_max_distance: int = 8     # Max pHash Hamming distance for near-duplicates
    dhash_max_distance: int = 6     # Must ALSO agree with phash (cuts false positives)


@dataclass
class BlurConfig:
    threshold: float = 20.0           # Below this Laplacian variance, flag as "blurry"
    min_sharp_gain_ratio: float = 1.15  # Save sharpened copy only if >= this much sharper


@dataclass
class NamingConfig:
    folder_format: str = "%Y-%m"            # strftime pattern for the per-period folder
    filename_format: str = "%Y%m%d_%H%M%S"  # strftime pattern for the renamed file
    preserve_original_filename: bool = False  # True: keep the source filename instead


@dataclass
class WhatsAppConfig:
    # "duplicate_only": only quarantine a WhatsApp-origin photo when it's an
    # actual exact/near duplicate of something else. "always": quarantine
    # every WhatsApp-origin photo regardless (the original, stricter policy).
    quarantine_policy: str = "duplicate_only"


@dataclass
class FacesConfig:
    dbscan_eps: float = 0.50                  # Lower = stricter face-cluster grouping
    dbscan_min_samples: int = 2               # Min faces to form a cluster
    cluster_match_max_distance: float = 0.6   # Max centroid distance to reuse a prior cluster ID
    link_style: str = "hardlink"              # "hardlink" (default) or "symlink"


@dataclass
class ToolkitConfig:
    dedup: DedupConfig = field(default_factory=DedupConfig)
    blur: BlurConfig = field(default_factory=BlurConfig)
    naming: NamingConfig = field(default_factory=NamingConfig)
    whatsapp: WhatsAppConfig = field(default_factory=WhatsAppConfig)
    faces: FacesConfig = field(default_factory=FacesConfig)


_SECTION_TYPES: dict[str, type] = {
    "dedup": DedupConfig,
    "blur": BlurConfig,
    "naming": NamingConfig,
    "whatsapp": WhatsAppConfig,
    "faces": FacesConfig,
}


_NAMING_SAMPLE_DT = datetime(2000, 1, 2, 3, 4, 5)


def validate_naming_config(naming: NamingConfig, context: str = "") -> None:
    """Reject a folder/filename format that could escape --output-dir.

    A naming format containing a path separator could escape --output-dir
    entirely: Path("/out") / "/etc/evil" silently discards the left side.
    A separator-free value can still escape it: "." or ".." contain neither
    character, yet Path(output_dir) / ".." resolves to output_dir's own
    parent. A strftime directive can also *render* to a value containing a
    separator even though the raw pattern doesn't (e.g. "%D" expands to
    "01/02/00" on Linux). Checked against both the raw pattern and the
    rendered value (using a fixed sample date), since either form could
    introduce an unintended directory component.

    Called both at config-load time and again at the start of
    run_pipeline/run_people_index, so a ToolkitConfig built or mutated
    directly in Python (bypassing load_config entirely) can't bypass this
    guard either.
    """
    for field_name in ("folder_format", "filename_format"):
        value = getattr(naming, field_name)
        if "/" in value or "\\" in value:
            raise ValueError(
                f"[naming].{field_name} must not contain a path separator "
                f"('/' or '\\\\'), got {value!r}{context}."
            )
        rendered = _NAMING_SAMPLE_DT.strftime(value)
        if "/" in rendered or "\\" in rendered:
            raise ValueError(
                f"[naming].{field_name} must not render to a value "
                f"containing a path separator, got {value!r} (-> {rendered!r})"
                f"{context}."
            )
        if rendered in {"", ".", ".."}:
            raise ValueError(
                f"[naming].{field_name} must not render to an empty, '.', or "
                f"'..' path component, got {value!r} (-> {rendered!r}){context}."
            )


def load_config(path: Path | None) -> ToolkitConfig:
    """Load a ToolkitConfig, merging a TOML file (if given) over defaults.

    `path=None` returns pure defaults (no config file in use). An unknown
    section or key raises ValueError instead of being silently ignored, so a
    typo in the config file surfaces immediately rather than quietly using
    the default.
    """
    cfg = ToolkitConfig()
    if path is None:
        return cfg

    with path.open("rb") as f:
        raw: dict[str, Any] = tomllib.load(f)

    for section_name, section_data in raw.items():
        if section_name not in _SECTION_TYPES:
            raise ValueError(
                f"Unknown config section '[{section_name}]' in {path}. "
                f"Valid sections: {', '.join(sorted(_SECTION_TYPES))}."
            )
        if not isinstance(section_data, dict):
            raise ValueError(f"Section '[{section_name}]' in {path} must be a table.")
        section_cls = _SECTION_TYPES[section_name]
        section_fields = {f.name: f for f in fields(section_cls)}
        unknown_keys = set(section_data) - set(section_fields)
        if unknown_keys:
            raise ValueError(
                f"Unknown key(s) {sorted(unknown_keys)} in [{section_name}] of {path}. "
                f"Valid keys: {sorted(section_fields)}."
            )
        defaults = section_cls()
        for key, value in section_data.items():
            expected_type = type(getattr(defaults, key))
            # TOML has no distinct "float literal without a decimal point";
            # an integer value is fine wherever a float is expected. Booleans
            # are deliberately rejected even where an int is expected (bool
            # is a subclass of int in Python) since no field here is boolean.
            type_ok = type(value) is expected_type or (
                expected_type is float and type(value) is int
            )
            if not type_ok:
                raise ValueError(
                    f"[{section_name}].{key} must be a {expected_type.__name__}, "
                    f"got {type(value).__name__} ({value!r}) in {path}."
                )
        setattr(cfg, section_name, section_cls(**section_data))

    if cfg.whatsapp.quarantine_policy not in {"duplicate_only", "always"}:
        raise ValueError(
            f"[whatsapp].quarantine_policy must be 'duplicate_only' or 'always', "
            f"got {cfg.whatsapp.quarantine_policy!r} in {path}."
        )
    if cfg.faces.link_style not in {"hardlink", "symlink"}:
        raise ValueError(
            f"[faces].link_style must be 'hardlink' or 'symlink', "
            f"got {cfg.faces.link_style!r} in {path}."
        )
    validate_naming_config(cfg.naming, context=f" in {path}")

    # Basic sanity ranges, catching nonsensical values early instead of
    # failing obscurely deep in the pipeline (or not failing at all, just
    # silently misbehaving).
    if cfg.dedup.phash_max_distance < 0:
        raise ValueError(f"[dedup].phash_max_distance must be >= 0, got {cfg.dedup.phash_max_distance!r} in {path}.")
    if cfg.dedup.dhash_max_distance < 0:
        raise ValueError(f"[dedup].dhash_max_distance must be >= 0, got {cfg.dedup.dhash_max_distance!r} in {path}.")
    if cfg.blur.threshold < 0:
        raise ValueError(f"[blur].threshold must be >= 0, got {cfg.blur.threshold!r} in {path}.")
    if cfg.blur.min_sharp_gain_ratio <= 0:
        raise ValueError(f"[blur].min_sharp_gain_ratio must be > 0, got {cfg.blur.min_sharp_gain_ratio!r} in {path}.")
    if cfg.faces.dbscan_eps <= 0:
        raise ValueError(f"[faces].dbscan_eps must be > 0, got {cfg.faces.dbscan_eps!r} in {path}.")
    if cfg.faces.dbscan_min_samples < 1:
        raise ValueError(f"[faces].dbscan_min_samples must be >= 1, got {cfg.faces.dbscan_min_samples!r} in {path}.")
    if cfg.faces.cluster_match_max_distance < 0:
        raise ValueError(
            f"[faces].cluster_match_max_distance must be >= 0, "
            f"got {cfg.faces.cluster_match_max_distance!r} in {path}."
        )

    return cfg
