"""Tests for config.py: TOML loading/merging over defaults, type/range
validation, and the naming-format path-escape guard.
"""

import pytest

from config import VERSION, load_config


def test_defaults_with_no_file():
    cfg = load_config(None)
    assert cfg.blur.threshold == 20.0
    assert cfg.dedup.phash_max_distance == 8
    assert cfg.dedup.dhash_max_distance == 6
    assert cfg.naming.folder_format == "%Y-%m"
    assert cfg.naming.filename_format == "%Y%m%d_%H%M%S"
    assert cfg.naming.preserve_original_filename is False
    assert cfg.whatsapp.quarantine_policy == "duplicate_only"
    assert cfg.faces.link_style == "hardlink"


def test_version_is_shared_by_both_scripts():
    # organize_media.py and build_people_index.py both import VERSION from
    # here instead of defining their own, so they can never drift apart.
    import build_people_index
    import organize_media

    assert organize_media.VERSION == VERSION
    assert build_people_index.VERSION == VERSION


def test_preserve_original_filename_can_be_enabled(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[naming]\npreserve_original_filename = true\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.naming.preserve_original_filename is True
    assert cfg.naming.folder_format == "%Y-%m"  # untouched default


def test_partial_override_keeps_other_defaults(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[blur]\nthreshold = 50.0\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.blur.threshold == 50.0
    assert cfg.blur.min_sharp_gain_ratio == 1.15  # untouched default
    assert cfg.dedup.phash_max_distance == 8  # untouched default


def test_unknown_section_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[not_a_real_section]\nfoo = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config section"):
        load_config(f)


def test_unknown_key_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[blur]\nnonexistent_key = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_config(f)


def test_invalid_whatsapp_policy_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text('[whatsapp]\nquarantine_policy = "sometimes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="quarantine_policy"):
        load_config(f)


def test_invalid_link_style_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text('[faces]\nlink_style = "copy"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="link_style"):
        load_config(f)


def test_valid_link_style_accepted(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text('[faces]\nlink_style = "symlink"\n', encoding="utf-8")
    cfg = load_config(f)
    assert cfg.faces.link_style == "symlink"


def test_wrong_type_for_numeric_field_raises(tmp_path):
    # A string where a float is expected must be rejected at load time, not
    # silently accepted and only fail much later, deep in the pipeline.
    f = tmp_path / "cfg.toml"
    f.write_text('[blur]\nthreshold = "not-a-number"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="threshold"):
        load_config(f)


def test_int_accepted_for_float_field(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[blur]\nthreshold = 50\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.blur.threshold == 50


def test_negative_phash_distance_raises(tmp_path):
    # A negative Hamming distance is nonsensical and must be rejected at
    # load time rather than silently accepted.
    f = tmp_path / "cfg.toml"
    f.write_text("[dedup]\nphash_max_distance = -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="phash_max_distance"):
        load_config(f)


def test_zero_dbscan_min_samples_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text("[faces]\ndbscan_min_samples = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dbscan_min_samples"):
        load_config(f)


def test_folder_format_with_path_separator_raises(tmp_path):
    # A naming format containing a path separator could escape --output-dir
    # entirely: Path("/out") / "/etc/evil" discards the left side and
    # resolves to "/etc/evil".
    f = tmp_path / "cfg.toml"
    f.write_text('[naming]\nfolder_format = "/etc/evil"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="folder_format"):
        load_config(f)


def test_filename_format_with_path_separator_raises(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text('[naming]\nfilename_format = "../escape_%Y"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="filename_format"):
        load_config(f)


def test_dotdot_folder_format_is_rejected(tmp_path):
    # ".." contains no '/' or '\\', so a separator-only check would miss it,
    # yet Path(output_dir) / ".." resolves to output_dir's own parent --
    # escaping the archive root entirely.
    f = tmp_path / "cfg.toml"
    f.write_text('[naming]\nfolder_format = ".."\n', encoding="utf-8")
    with pytest.raises(ValueError, match="folder_format"):
        load_config(f)


def test_dot_filename_format_is_rejected(tmp_path):
    f = tmp_path / "cfg.toml"
    f.write_text('[naming]\nfilename_format = "."\n', encoding="utf-8")
    with pytest.raises(ValueError, match="filename_format"):
        load_config(f)
