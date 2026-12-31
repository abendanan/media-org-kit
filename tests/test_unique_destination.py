"""Tests for destination filename/path generation: date-based renaming,
preserve_original_filename, and collision-safe unique_destination()."""

from datetime import datetime
from pathlib import Path

from organize_media import MediaRecord, dest_filename, unique_destination


def make_rec(source: Path, dt=None) -> MediaRecord:
    return MediaRecord(
        source=source,
        media_type="photo",
        dt=dt,
        date_source="exif" if dt else "none",
        gps=None,
        sha256="deadbeef",
        phash=None,
        dhash=None,
        width=100,
        height=100,
        size_bytes=123,
        is_whatsapp_any=False,
        is_whatsapp_sent=False,
        is_screenshot=False,
        blur_score=None,
        face_count=0,
    )


def test_dest_filename_uses_resolved_datetime(tmp_path):
    rec = make_rec(tmp_path / "IMG-20250318-WA0000.jpg", dt=datetime(2025, 3, 18, 12, 0, 0))
    assert dest_filename(rec, "%Y%m%d_%H%M%S") == "20250318_120000.jpg"


def test_dest_filename_respects_custom_format(tmp_path):
    rec = make_rec(tmp_path / "photo.jpg", dt=datetime(2025, 3, 18, 12, 0, 0))
    assert dest_filename(rec, "%Y-%m-%d_%H-%M-%S") == "2025-03-18_12-00-00.jpg"


def test_dest_filename_falls_back_to_original_name_without_date(tmp_path):
    rec = make_rec(tmp_path / "mystery.jpg", dt=None)
    assert dest_filename(rec, "%Y%m%d_%H%M%S") == "mystery.jpg"


def test_dest_filename_preserves_original_name_even_with_resolved_date(tmp_path):
    rec = make_rec(tmp_path / "vacation_beach.jpg", dt=datetime(2025, 3, 18, 12, 0, 0))
    assert (
        dest_filename(rec, "%Y%m%d_%H%M%S", preserve_original_filename=True)
        == "vacation_beach.jpg"
    )


def test_dest_filename_default_still_renames_when_not_preserving(tmp_path):
    rec = make_rec(tmp_path / "vacation_beach.jpg", dt=datetime(2025, 3, 18, 12, 0, 0))
    assert dest_filename(rec, "%Y%m%d_%H%M%S") == "20250318_120000.jpg"


def test_unique_destination_still_applies_with_preserved_filenames(tmp_path):
    # Two different source photos that happen to share a filename must still
    # get distinct destinations when preserve_original_filename is enabled.
    rec_a = make_rec(tmp_path / "a" / "IMG_0001.jpg")
    rec_b = make_rec(tmp_path / "b" / "IMG_0001.jpg")
    name_a = dest_filename(rec_a, "%Y%m%d_%H%M%S", preserve_original_filename=True)
    name_b = dest_filename(rec_b, "%Y%m%d_%H%M%S", preserve_original_filename=True)
    assert name_a == name_b == "IMG_0001.jpg"

    planned: set[Path] = set()
    dest_a = unique_destination(tmp_path / "out" / name_a, planned)
    dest_b = unique_destination(tmp_path / "out" / name_b, planned)
    assert dest_a != dest_b
    assert dest_a == tmp_path / "out" / "IMG_0001.jpg"
    assert dest_b == tmp_path / "out" / "IMG_0001_1.jpg"


def test_unique_destination_no_collision(tmp_path):
    dest = tmp_path / "photo.jpg"
    assert unique_destination(dest) == dest


def test_unique_destination_collision_on_disk(tmp_path):
    dest = tmp_path / "photo.jpg"
    dest.write_bytes(b"existing file")
    result = unique_destination(dest)
    assert result == tmp_path / "photo_1.jpg"


def test_unique_destination_multiple_collisions_on_disk(tmp_path):
    dest = tmp_path / "photo.jpg"
    dest.write_bytes(b"x")
    (tmp_path / "photo_1.jpg").write_bytes(b"x")
    (tmp_path / "photo_2.jpg").write_bytes(b"x")
    result = unique_destination(dest)
    assert result == tmp_path / "photo_3.jpg"


def test_unique_destination_planned_set_tracks_in_run_collisions(tmp_path):
    # Nothing on disk yet (dry-run scenario), but two records resolve to the
    # same destination in the same run -- the preview must still show the
    # collision suffix that --apply would actually produce.
    planned: set[Path] = set()
    dest = tmp_path / "photo.jpg"
    first = unique_destination(dest, planned)
    second = unique_destination(dest, planned)
    assert first == dest
    assert second == tmp_path / "photo_1.jpg"
    assert first != second
