"""Tests for _paths_overlap(): the guard preventing any --source-dir from
being the same as, or nested inside, --output-dir (or another --source-dir),
in either direction.
"""

from organize_media import _paths_overlap


def test_identical_paths_overlap(tmp_path):
    assert _paths_overlap(tmp_path, tmp_path) is True


def test_nested_output_inside_source_overlaps(tmp_path):
    source_dir = tmp_path
    output_dir = tmp_path / "organized"
    output_dir.mkdir()
    assert _paths_overlap(source_dir, output_dir) is True
    assert _paths_overlap(output_dir, source_dir) is True


def test_disjoint_sibling_dirs_do_not_overlap(tmp_path):
    source_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    source_dir.mkdir()
    output_dir.mkdir()
    assert _paths_overlap(source_dir, output_dir) is False
