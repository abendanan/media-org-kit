"""Tests for the _face_review/ representative-face sheets feature.

Covers: selection order (centroid proximity, then bbox-area as a quality
proxy, deduplicated to one face per photo), graceful handling of a missing/
unreadable source photo, dry-run write suppression, reconciliation of sheet
files when a cluster's composition changes across runs, ownership-aware
overwrite/delete safety (never touching a file this tool didn't create),
path containment against a malicious cluster ID, and EXIF-orientation
correctness of face crops.
"""

import os
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from PIL import Image

import build_people_index as bpi
from config import ToolkitConfig


def _make_test_photo(path, color=(255, 0, 0), size=(40, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")


def _entry(photo_path, encoding, box=(0, 10, 10, 0)):
    top, right, bottom, left = box
    return bpi.FaceEntry(
        photo_path=str(photo_path),
        face_index=0,
        top=top,
        right=right,
        bottom=bottom,
        left=left,
        encoding=encoding,
    )


def test_rank_cluster_faces_orders_by_centroid_distance(tmp_path):
    centroid = np.array([0.0] * 128)
    near = _entry(tmp_path / "near.jpg", [0.01] * 128)
    far = _entry(tmp_path / "far.jpg", [1.0] * 128)
    ranked = bpi._rank_cluster_faces([far, near], centroid)
    assert [e.photo_path for e in ranked] == [str(near.photo_path), str(far.photo_path)]


def test_rank_cluster_faces_prefers_larger_bbox_on_distance_tie(tmp_path):
    centroid = np.array([0.0] * 128)
    small = _entry(tmp_path / "small.jpg", [0.0] * 128, box=(0, 10, 10, 0))  # area 100
    big = _entry(tmp_path / "big.jpg", [0.0] * 128, box=(0, 50, 50, 0))  # area 2500
    ranked = bpi._rank_cluster_faces([small, big], centroid)
    assert ranked[0].photo_path == str(big.photo_path)


def test_rank_cluster_faces_keeps_one_face_per_photo(tmp_path):
    centroid = np.array([0.0] * 128)
    photo = tmp_path / "group.jpg"
    face_a = _entry(photo, [0.0] * 128, box=(0, 10, 10, 0))
    face_b = _entry(photo, [0.01] * 128, box=(0, 20, 20, 0))
    ranked = bpi._rank_cluster_faces([face_a, face_b], centroid)
    assert len(ranked) == 1


def test_crop_face_returns_none_for_missing_photo(tmp_path):
    entry = _entry(tmp_path / "does_not_exist.jpg", [0.0] * 128)
    assert bpi._crop_face(entry, (160, 160)) is None


def test_crop_face_returns_none_for_unreadable_photo(tmp_path):
    bogus = tmp_path / "corrupt.jpg"
    bogus.write_bytes(b"not actually a jpeg")
    entry = _entry(bogus, [0.0] * 128)
    assert bpi._crop_face(entry, (160, 160)) is None


def test_crop_face_succeeds_for_valid_photo(tmp_path):
    photo = tmp_path / "ok.jpg"
    _make_test_photo(photo)
    entry = _entry(photo, [0.0] * 128, box=(5, 25, 25, 5))
    crop = bpi._crop_face(entry, (160, 160))
    assert crop is not None


def test_build_face_review_sheets_skips_cluster_when_all_sources_missing(tmp_path):
    output_dir = tmp_path / "organized"
    entry = _entry(tmp_path / "gone.jpg", [0.0] * 128)
    bpi.build_face_review_sheets(
        [entry], ["cluster_000"], {"cluster_000": [0.0] * 128}, {}, output_dir, dry_run=False,
    )
    # Graceful degradation: no sheet is written rather than an empty/broken one.
    assert not (output_dir / "_face_review" / "cluster_000.jpg").exists()


def test_apply_run_writes_sheet_for_real_cluster(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    photo2 = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo1)
    _make_test_photo(photo2)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [bpi.FaceEntry(photo_path=str(p), face_index=0, top=0, right=10, bottom=10, left=0, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)

    sheet = organized_dir / "_face_review" / "cluster_000.jpg"
    assert sheet.exists()


def test_dry_run_does_not_write_sheets(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    photo2 = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo1)
    _make_test_photo(photo2)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [bpi.FaceEntry(photo_path=str(p), face_index=0, top=0, right=10, bottom=10, left=0, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=True)

    assert not (organized_dir / "_face_review").exists()


def test_singleton_face_gets_unclustered_sheet_not_a_named_cluster(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)

    monkeypatch.setattr(
        bpi, "extract_faces_for_photo",
        lambda p, model="hog": [bpi.FaceEntry(photo_path=str(p), face_index=0, top=0, right=10, bottom=10, left=0, encoding=[0.1] * 128)],
    )
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)

    face_review_dir = organized_dir / "_face_review"
    assert (face_review_dir / "unclustered.jpg").exists()
    assert list(face_review_dir.glob("cluster_*.jpg")) == []


def test_sheet_removed_when_its_cluster_no_longer_exists(tmp_path):
    output_dir = tmp_path / "organized"
    photo = tmp_path / "src" / "a.jpg"
    _make_test_photo(photo)
    photo2 = tmp_path / "src" / "b.jpg"
    _make_test_photo(photo2)

    entries = [_entry(photo, [0.1] * 128), _entry(photo2, [0.1001] * 128)]
    centroids = {"cluster_000": [0.1] * 128}
    bpi.build_face_review_sheets(
        entries, ["cluster_000", "cluster_000"], centroids, {}, output_dir, dry_run=False,
    )
    assert (output_dir / "_face_review" / "cluster_000.jpg").exists()

    # Second run: cluster_000 is gone (renamed/merged away) -- the stale
    # sheet must be reconciled away since it no longer corresponds to
    # anything, exactly like a stale by_person/ link.
    bpi.build_face_review_sheets([], [], {}, {}, output_dir, dry_run=False)
    assert not (output_dir / "_face_review" / "cluster_000.jpg").exists()


def test_sheet_reconciliation_is_skipped_in_dry_run(tmp_path):
    output_dir = tmp_path / "organized"
    photo = tmp_path / "src" / "a.jpg"
    _make_test_photo(photo)
    photo2 = tmp_path / "src" / "b.jpg"
    _make_test_photo(photo2)

    entries = [_entry(photo, [0.1] * 128), _entry(photo2, [0.1001] * 128)]
    centroids = {"cluster_000": [0.1] * 128}
    bpi.build_face_review_sheets(
        entries, ["cluster_000", "cluster_000"], centroids, {}, output_dir, dry_run=False,
    )
    assert (output_dir / "_face_review" / "cluster_000.jpg").exists()

    bpi.build_face_review_sheets([], [], {}, {}, output_dir, dry_run=True)
    # Still there -- a dry run previews but must not delete real files.
    assert (output_dir / "_face_review" / "cluster_000.jpg").exists()


def test_sheet_write_never_corrupts_a_hard_linked_file(tmp_path):
    # A pre-existing hard link at the sheet's target path shares its inode
    # with another file; Image.save() would write through it in place and
    # corrupt that file's bytes. A legacy filename-only manifest does not
    # prove ownership. Preserve the existing alias rather than writing
    # through it or replacing it.
    output_dir = tmp_path / "organized"
    review_dir = output_dir / "_face_review"
    review_dir.mkdir(parents=True)

    real_photo = tmp_path / "real_photo.jpg"
    _make_test_photo(real_photo, color=(9, 9, 9))
    original_bytes = real_photo.read_bytes()
    sheet_path = review_dir / "cluster_000.jpg"
    os.link(real_photo, sheet_path)
    bpi.save_manifest(output_dir / bpi.FACE_REVIEW_MANIFEST_FILENAME, {"cluster_000.jpg"})

    photo = tmp_path / "src" / "a.jpg"
    _make_test_photo(photo)
    photo2 = tmp_path / "src" / "b.jpg"
    _make_test_photo(photo2)
    entries = [_entry(photo, [0.1] * 128), _entry(photo2, [0.1001] * 128)]
    centroids = {"cluster_000": [0.1] * 128}
    bpi.build_face_review_sheets(
        entries, ["cluster_000", "cluster_000"], centroids, {}, output_dir, dry_run=False,
    )

    assert sheet_path.exists()
    assert real_photo.read_bytes() == original_bytes
    assert sheet_path.read_bytes() == original_bytes


def test_unrelated_file_in_face_review_dir_survives_reconciliation(tmp_path):
    # A file this tool never created (no manifest entry) must never be
    # deleted, even when it isn't part of this run's desired sheet set.
    output_dir = tmp_path / "organized"
    review_dir = output_dir / "_face_review"
    review_dir.mkdir(parents=True)
    unrelated = review_dir / "vacation_photo.jpg"
    unrelated.write_bytes(b"not generated by this tool")

    bpi.build_face_review_sheets([], [], {}, {}, output_dir, dry_run=False)

    assert unrelated.exists()
    assert unrelated.read_bytes() == b"not generated by this tool"


def test_unowned_file_colliding_with_a_cluster_name_is_not_overwritten(tmp_path):
    # Same idea, but the unrelated file's name happens to collide with a
    # cluster this run would otherwise write a sheet for.
    output_dir = tmp_path / "organized"
    review_dir = output_dir / "_face_review"
    review_dir.mkdir(parents=True)
    colliding = review_dir / "cluster_000.jpg"
    colliding.write_bytes(b"unrelated pre-existing file")

    photo = tmp_path / "src" / "a.jpg"
    _make_test_photo(photo)
    photo2 = tmp_path / "src" / "b.jpg"
    _make_test_photo(photo2)
    entries = [_entry(photo, [0.1] * 128), _entry(photo2, [0.1001] * 128)]
    centroids = {"cluster_000": [0.1] * 128}
    bpi.build_face_review_sheets(
        entries, ["cluster_000", "cluster_000"], centroids, {}, output_dir, dry_run=False,
    )

    assert colliding.read_bytes() == b"unrelated pre-existing file"


def test_malicious_cluster_id_cannot_escape_face_review_dir(tmp_path):
    # cluster IDs can originate from user-editable JSON (cluster_centroids.json,
    # people_names.json keys reused as reserved IDs); a value crafted as a
    # path (e.g. "../../outside") must not let a sheet be written outside
    # _face_review/.
    output_dir = tmp_path / "organized"
    malicious_cid = "../../outside"
    photo = tmp_path / "src" / "a.jpg"
    _make_test_photo(photo)
    photo2 = tmp_path / "src" / "b.jpg"
    _make_test_photo(photo2)
    entries = [_entry(photo, [0.1] * 128), _entry(photo2, [0.1001] * 128)]
    centroids = {malicious_cid: [0.1] * 128}
    bpi.build_face_review_sheets(
        entries, [malicious_cid, malicious_cid], centroids, {}, output_dir, dry_run=False,
    )

    assert not (tmp_path / "outside.jpg").exists()
    assert not (output_dir.parent / "outside.jpg").exists()
    # Invalid IDs are rejected rather than mapped onto a valid cluster name.
    assert not list((output_dir / "_face_review").glob("*.jpg"))


def test_genuinely_zero_faces_reconciles_stale_sheets(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    photo2 = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo1)
    _make_test_photo(photo2)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [bpi.FaceEntry(photo_path=str(p), face_index=0, top=0, right=10, bottom=10, left=0, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)
    sheet = organized_dir / "_face_review" / "cluster_000.jpg"
    assert sheet.exists()

    (organized_dir / "face_cache.pkl").unlink(missing_ok=True)
    # A reliable (not failed/incomplete) scan that now finds zero faces --
    # e.g. the photos were replaced with non-face content -- so the stale
    # sheet is genuinely gone, not just unscanned.
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [])
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)

    assert not sheet.exists()


def test_incomplete_scan_preserves_existing_face_review_sheets(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    photo2 = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo1)
    _make_test_photo(photo2)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [bpi.FaceEntry(photo_path=str(p), face_index=0, top=0, right=10, bottom=10, left=0, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)
    sheet = organized_dir / "_face_review" / "cluster_000.jpg"
    assert sheet.exists()

    (organized_dir / "face_cache.pkl").unlink(missing_ok=True)

    def unavailable(*a, **kw):
        raise RuntimeError("detector temporarily unavailable")

    monkeypatch.setattr(bpi, "extract_faces_for_photo", unavailable)
    try:
        bpi.run_people_index(organized_dir, config=ToolkitConfig(), dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    # An incomplete/failed scan must never be mistaken for a confirmed
    # zero-faces result -- the existing sheet must survive untouched.
    assert sheet.exists()


def test_crop_face_uses_raw_orientation_matching_face_recognition_coordinates(tmp_path):
    # face_recognition.load_image_file() does not apply EXIF orientation, so
    # entry.top/right/bottom/left are coordinates in the photo's RAW
    # (un-rotated) pixel grid. A crop implementation that exif-transposes the
    # image BEFORE cropping would, once width/height swap under rotation,
    # sample an entirely different (or out-of-range, clamped) region.
    raw = Image.new("RGB", (100, 50), color=(0, 0, 0))
    for x in range(70, 90):
        for y in range(10, 30):
            raw.putpixel((x, y), (255, 0, 0))
    exif = raw.getexif()
    exif[0x0112] = 6  # claims the raw image needs rotating 90 deg for display
    photo = tmp_path / "rotated.jpg"
    raw.save(photo, format="JPEG", exif=exif)

    entry = bpi.FaceEntry(
        photo_path=str(photo), face_index=0, top=10, right=90, bottom=30, left=70,
        encoding=[0.0] * 128,
    )
    crop = bpi._crop_face(entry, (200, 200))
    assert crop is not None
    cx, cy = crop.width // 2, crop.height // 2
    r, g, b = crop.convert("RGB").getpixel((cx, cy))
    assert r > 150 and g < 100 and b < 100


@pytest.mark.parametrize("still_desired", [True, False])
def test_user_replaced_manifest_owned_sheet_is_preserved(tmp_path, still_desired):
    """A known filename is not proof that the current file belongs to us."""
    output = tmp_path / "organized"
    photo = tmp_path / "src.jpg"
    _make_test_photo(photo)
    entries = [_entry(photo, [0.0] * 128)]
    ids = ["cluster_000"]
    centroids = {"cluster_000": [0.0] * 128}
    bpi.build_face_review_sheets(entries, ids, centroids, {}, output, dry_run=False)
    sheet = output / "_face_review" / "cluster_000.jpg"
    sheet.unlink()
    sheet.write_bytes(b"user replacement, not generated")
    bpi.build_face_review_sheets(
        entries if still_desired else [], ids if still_desired else [],
        centroids, {}, output, dry_run=False,
    )
    assert sheet.read_bytes() == b"user replacement, not generated"


def test_face_review_manifest_cannot_delete_outside_archive(tmp_path):
    """Even a matching SHA-256 does not authorize a traversing filename."""
    import hashlib

    output = tmp_path / "organized"
    (output / "_face_review").mkdir(parents=True)
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"keep")
    manifest = output / bpi.FACE_REVIEW_MANIFEST_FILENAME
    manifest.write_text(json.dumps({
        "version": 1,
        "files": {"../../outside.jpg": hashlib.sha256(outside.read_bytes()).hexdigest()},
    }))
    bpi.build_face_review_sheets([], [], {}, {}, output, dry_run=False)
    assert outside.read_bytes() == b"keep"


def test_legacy_face_review_manifest_cannot_delete_outside_archive(tmp_path):
    output = tmp_path / "organized"
    (output / "_face_review").mkdir(parents=True)
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"keep")
    bpi.save_manifest(output / bpi.FACE_REVIEW_MANIFEST_FILENAME, {"../../outside.jpg"})
    bpi.build_face_review_sheets([], [], {}, {}, output, dry_run=False)
    assert outside.read_bytes() == b"keep"


def test_face_sheet_uses_fresh_temp_file_not_hardlinked_staging_path(tmp_path):
    """Atomic rename is only safe if the staging file itself is new."""
    original = tmp_path / "original.jpg"
    _make_test_photo(original)
    before = original.read_bytes()
    review_dir = tmp_path / "_face_review"
    review_dir.mkdir()
    out = review_dir / "cluster_000.jpg"
    poisoned_tmp = out.with_name(out.name + ".tmp")
    os.link(original, poisoned_tmp)
    bpi._write_face_sheet_atomically(Image.new("RGB", (40, 40), "green"), out)
    assert original.read_bytes() == before
    assert poisoned_tmp.read_bytes() == before
    assert out.exists()


def test_partially_failed_scan_keeps_existing_face_sheets(tmp_path, monkeypatch):
    """A mix of detected faces and failed images is not a reliable rescan."""
    organized = tmp_path / "organized"
    p1 = organized / "2026-01" / "a.jpg"
    p2 = organized / "2026-01" / "b.jpg"
    _make_test_photo(p1)
    _make_test_photo(p2)
    monkeypatch.setattr(
        bpi, "extract_faces_for_photo", lambda p, model="hog": [_entry(p, [0.0] * 128)]
    )
    bpi.run_people_index(organized, config=ToolkitConfig(), dry_run=False)
    sheet = organized / "_face_review" / "cluster_000.jpg"
    before = sheet.read_bytes()
    (organized / "face_cache.pkl").unlink()
    def partial(p, model="hog"):
        if p.name == "b.jpg":
            raise OSError("temporarily unreadable")
        return [_entry(p, [0.0] * 128)]
    monkeypatch.setattr(bpi, "extract_faces_for_photo", partial)
    bpi.run_people_index(organized, config=ToolkitConfig(), dry_run=False)
    assert sheet.read_bytes() == before


def test_face_manifest_uses_fresh_temp_file(tmp_path):
    original = tmp_path / "original.txt"
    original.write_bytes(b"keep")
    manifest = tmp_path / bpi.FACE_REVIEW_MANIFEST_FILENAME
    poisoned_tmp = manifest.with_name(manifest.name + ".tmp")
    os.link(original, poisoned_tmp)
    bpi._save_face_sheet_manifest(manifest, {})
    assert original.read_bytes() == b"keep"
    assert poisoned_tmp.read_bytes() == b"keep"
    assert json.loads(manifest.read_text()) == {"version": 1, "files": {}}
