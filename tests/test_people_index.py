"""Tests for build_people_index.py: face-link/manifest safety, cluster-ID
stability across runs, cache integrity, and recovery from corrupt state
files.

No test in this module calls the real face detector
(extract_faces_for_photo is always monkeypatched), and build_people_index
imports face_recognition (dlib) lazily inside that function rather than at
module level -- so this module needs only sklearn, not dlib's multi-minute
compile, and can run in CI.
"""

import csv
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("sklearn")

import json

from PIL import Image

import build_people_index as bpi
from config import ToolkitConfig


def _make_test_photo(path, color=(255, 0, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path, format="JPEG")


def _fake_face_entry(photo_path, encoding=None):
    return bpi.FaceEntry(
        photo_path=str(photo_path),
        face_index=0,
        top=0,
        right=10,
        bottom=10,
        left=0,
        encoding=encoding or [0.1] * 128,
    )


# --- ensure_link must never clobber an unrelated file -----------------------


def test_ensure_link_refuses_to_overwrite_unrelated_file(tmp_path):
    target = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(target)

    link_path = tmp_path / "by_person" / "Alice" / "link.jpg"
    link_path.parent.mkdir(parents=True)
    link_path.write_bytes(b"unrelated pre-existing file, not managed by this tool")

    ok = bpi.ensure_link(target, link_path, dry_run=False, link_style="hardlink", owned_paths=set())
    assert ok is False
    assert link_path.read_bytes() == b"unrelated pre-existing file, not managed by this tool"


def test_ensure_link_replaces_its_own_previously_owned_stale_link(tmp_path):
    target = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(target)

    old_target = tmp_path / "2026-01" / "old.jpg"
    old_target.write_bytes(b"old content")
    link_path = tmp_path / "by_person" / "Alice" / "link.jpg"
    link_path.parent.mkdir(parents=True)
    os.link(str(old_target), str(link_path))  # simulate a link this tool created last run

    ok = bpi.ensure_link(
        target, link_path, dry_run=False, link_style="hardlink", owned_paths={str(link_path)}
    )
    assert ok is True
    assert link_path.read_bytes() == target.read_bytes()


def test_ensure_link_is_idempotent_when_already_correct(tmp_path):
    target = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(target)
    link_path = tmp_path / "by_person" / "Alice" / "link.jpg"
    link_path.parent.mkdir(parents=True)
    os.link(str(target), str(link_path))

    ok = bpi.ensure_link(target, link_path, dry_run=False, link_style="hardlink", owned_paths=set())
    assert ok is True
    assert link_path.samefile(target)


# --- stale by_person/ links must be reconciled, not just added --------------


def test_stale_link_removed_when_cluster_renamed_and_rerun(tmp_path, monkeypatch):
    # DBSCAN's default min_samples=2 marks a lone face as noise ("unclustered"),
    # so two photos with near-identical encodings are needed to form a real
    # cluster_000.
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    photo2 = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo1)
    _make_test_photo(photo2)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [_fake_face_entry(p, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)

    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    first_links = list((organized_dir / "by_person").rglob("*.jpg"))
    assert len(first_links) == 2
    assert {p.parent.name for p in first_links} == {"cluster_000"}

    (organized_dir / "people_names.json").write_text(
        json.dumps({"cluster_000": "Alice"}), encoding="utf-8"
    )
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    remaining_dirs = {p.parent.name for p in (organized_dir / "by_person").rglob("*.jpg")}
    assert remaining_dirs == {"Alice"}
    assert not (organized_dir / "by_person" / "cluster_000").exists()


def test_no_faces_branch_preserves_last_surviving_link(tmp_path, monkeypatch):
    """When the original photo is gone and its by_person/ hard link is the
    only remaining copy of the bytes, a run that now finds zero faces must
    NOT unlink it -- that would permanently destroy the user's last copy."""
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    original_bytes = photo1.read_bytes()

    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    link = next((organized_dir / "by_person").rglob("*.jpg"))

    photo1.unlink()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert link.exists()
    assert link.read_bytes() == original_bytes


# --- manifest-driven deletion must never destroy data it cannot verify is ---
# --- safe to remove ----------------------------------------------------------


def test_copying_archive_never_deletes_old_archive_links(tmp_path, monkeypatch):
    """A copied archive's manifest still lists the OLD archive's absolute
    paths. Running people-index on the copy must never reach back and delete
    files in the original archive just because they look "stale" relative to
    the copy's own desired set."""
    organized_old = tmp_path / "old"
    organized_new = tmp_path / "new"
    photo_old = organized_old / "2026-01" / "a.jpg"
    _make_test_photo(photo_old)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    cfg = ToolkitConfig()
    cfg.faces.dbscan_min_samples = 1
    bpi.run_people_index(organized_old, config=cfg, dry_run=False)
    old_link = next((organized_old / "by_person").rglob("*.jpg"))

    shutil.copytree(organized_old, organized_new)
    bpi.run_people_index(organized_new, config=cfg, dry_run=False)

    assert old_link.exists()


def test_owned_path_replaced_by_user_file_is_not_deleted(tmp_path, monkeypatch):
    """If a user deletes a tool-owned link and drops their own file at that
    same path, a later run that considers the path stale must not delete it
    -- it is no longer the tool's data to manage."""
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    cfg = ToolkitConfig()
    cfg.faces.dbscan_min_samples = 1
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    link = next((organized_dir / "by_person").rglob("*.jpg"))

    link.unlink()
    link.write_bytes(b"unrelated user replacement")
    (organized_dir / "people_names.json").write_text(
        json.dumps({"cluster_000": "Alice"}), encoding="utf-8"
    )
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert link.read_bytes() == b"unrelated user replacement"


def test_last_surviving_hardlink_preserved(tmp_path, monkeypatch):
    """Deleting the original photo leaves its by_person/ hard link as the
    only reference to that inode's data (nlink drops to 1). A subsequent
    stale-link cleanup must refuse to remove it rather than permanently
    losing the user's only remaining copy."""
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    original_bytes = photo1.read_bytes()
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    cfg = ToolkitConfig()
    cfg.faces.dbscan_min_samples = 1
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    photo1.unlink()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert any(
        f.is_file() and f.read_bytes() == original_bytes
        for f in organized_dir.rglob("*.jpg")
    )


# --- cache integrity ---------------------------------------------------------


def test_cache_fingerprint_includes_detection_model(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)

    calls = []

    def fake_extract(photo_path, model="hog"):
        calls.append(model)
        return [_fake_face_entry(photo_path)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, detection_model="hog", config=cfg, dry_run=False)
    bpi.run_people_index(organized_dir, detection_model="cnn", config=cfg, dry_run=False)

    assert calls == ["hog", "cnn"]


def test_failed_extraction_is_retried_next_run_not_cached_as_zero_faces(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)

    attempt = {"n": 0}

    def flaky_extract(photo_path, model="hog"):
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise RuntimeError("transient failure")
        return [_fake_face_entry(photo_path)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", flaky_extract)
    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert attempt["n"] == 2
    assert list((organized_dir / "by_person").rglob("*.jpg"))


def test_corrupt_names_map_is_backed_up_not_silently_discarded(tmp_path):
    names_path = tmp_path / "people_names.json"
    names_path.write_text("{not valid json", encoding="utf-8")

    names_map = bpi.load_or_update_names_map(names_path, ["cluster_000"], dry_run=False)
    assert names_map == {"cluster_000": ""}
    backups = list(tmp_path.glob("people_names.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{not valid json"


def test_corrupt_centroids_file_is_backed_up_not_silently_discarded(tmp_path):
    centroids_path = tmp_path / "cluster_centroids.json"
    centroids_path.write_text("{not valid json", encoding="utf-8")

    result, safe_to_write = bpi.load_centroids(centroids_path)
    assert result == {}
    assert safe_to_write is True
    backups = list(tmp_path.glob("cluster_centroids.json.corrupt-*"))
    assert len(backups) == 1


# --- misleading output after empty scans, corruption, or a broken link ------
# --- style must not occur ----------------------------------------------------


def test_corrupt_names_map_backup_skipped_in_dry_run(tmp_path):
    names_path = tmp_path / "people_names.json"
    names_path.write_text("{not valid json", encoding="utf-8")

    names_map = bpi.load_or_update_names_map(names_path, ["cluster_000"], dry_run=True)
    assert names_map == {"cluster_000": ""}
    assert list(tmp_path.glob("people_names.json.corrupt-*")) == []


def test_corrupt_centroids_backup_skipped_in_dry_run(tmp_path):
    centroids_path = tmp_path / "cluster_centroids.json"
    centroids_path.write_text("{not valid json", encoding="utf-8")

    result, safe_to_write = bpi.load_centroids(centroids_path, dry_run=True)
    assert result == {}
    assert safe_to_write is True
    assert list(tmp_path.glob("cluster_centroids.json.corrupt-*")) == []


def test_no_faces_branch_rewrites_csvs_to_empty(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    assert list(csv.DictReader((organized_dir / "people_index.csv").open(encoding="utf-8")))

    photo1.unlink()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    index_rows = list(csv.DictReader((organized_dir / "people_index.csv").open(encoding="utf-8")))
    sample_rows = list(csv.DictReader((organized_dir / "cluster_samples.csv").open(encoding="utf-8")))
    assert index_rows == []
    assert sample_rows == []


def test_next_cluster_id_avoids_ids_reserved_in_names_map_after_centroid_reset(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo_a = organized_dir / "2026-01" / "a.jpg"
    photo_b = organized_dir / "2026-01" / "b.jpg"
    _make_test_photo(photo_a)
    _make_test_photo(photo_b)

    def fake_extract(p, model="hog"):
        enc = [0.1] * 128 if p.name == "a.jpg" else [0.1001] * 128
        return [_fake_face_entry(p, encoding=enc)]

    monkeypatch.setattr(bpi, "extract_faces_for_photo", fake_extract)
    cfg = ToolkitConfig()
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    (organized_dir / "people_names.json").write_text(
        json.dumps({"cluster_000": "Alice"}), encoding="utf-8"
    )

    # Simulate cluster_centroids.json being found corrupt and reset -- it no
    # longer blocks reuse of "cluster_000", but people_names.json survives.
    (organized_dir / "cluster_centroids.json").write_text("{not valid json", encoding="utf-8")

    # c/d (a second, unrelated person, needs 2 photos to form a real cluster
    # rather than DBSCAN noise) sort/scan before 2026-01, so DBSCAN assigns
    # their cluster raw label 0 first -- which would reclaim "cluster_000"
    # (reserved for Alice) if people_names.json's existing IDs aren't also
    # considered.
    photo_c = organized_dir / "2025-01" / "c.jpg"
    photo_d = organized_dir / "2025-01" / "d.jpg"
    _make_test_photo(photo_c)
    _make_test_photo(photo_d)
    encodings = {
        "a.jpg": [0.1] * 128, "b.jpg": [0.1001] * 128,
        "c.jpg": [0.9] * 128, "d.jpg": [0.9001] * 128,
    }
    monkeypatch.setattr(
        bpi, "extract_faces_for_photo",
        lambda p, model="hog": [_fake_face_entry(p, encoding=encodings[p.name])],
    )

    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    index_rows = list(csv.DictReader((organized_dir / "people_index.csv").open(encoding="utf-8")))
    c_row = next(r for r in index_rows if r["photo_path"] == str(photo_c))
    # The unrelated new cluster must never reuse "cluster_000" -- doing so
    # would silently inherit Alice's name for a different person.
    assert c_row["cluster_id"] != "cluster_000"


def test_relative_symlink_target_resolves_to_original(tmp_path, monkeypatch):
    _make_test_photo(tmp_path / "2026-01" / "a.jpg")
    monkeypatch.chdir(tmp_path)
    target = Path("2026-01/a.jpg")
    link = Path("by_person/Alice/a.jpg")

    assert bpi.ensure_link(target, link, dry_run=False, link_style="symlink")
    assert link.exists() and link.samefile(target)


# --- a user file at a path the tool still wants to manage must not be -------
# --- clobbered by ensure_link's own create/overwrite path (as opposed to ----
# --- the separate stale-link cleanup covered above) -------------------------


def test_user_replacement_at_still_desired_path_is_not_overwritten(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    cfg = ToolkitConfig()
    cfg.faces.dbscan_min_samples = 1
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)
    link = next((organized_dir / "by_person").rglob("*.jpg"))

    link.unlink()
    link.write_bytes(b"unrelated user file")
    # The cluster/link path is unchanged, so this goes through ensure_link's
    # own overwrite check, not the separate stale-link cleanup pass.
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert link.read_bytes() == b"unrelated user file"


def test_last_copy_at_still_desired_path_is_not_overwritten(tmp_path, monkeypatch):
    organized_dir = tmp_path / "organized"
    photo1 = organized_dir / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    original_bytes = photo1.read_bytes()
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    cfg = ToolkitConfig()
    cfg.faces.dbscan_min_samples = 1
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    # The original is deleted and a different photo takes its place at the
    # same path -- the old link content is the only remaining copy of the
    # original bytes and must survive somewhere in the archive.
    photo1.unlink()
    _make_test_photo(photo1, color=(10, 200, 10))
    bpi.run_people_index(organized_dir, config=cfg, dry_run=False)

    assert any(f.read_bytes() == original_bytes for f in organized_dir.rglob("*.jpg"))


# --- a symlinked directory/file under the archive must never let output -----
# --- escape to an arbitrary external location -------------------------------


def test_people_link_parent_symlink_cannot_write_outside_archive(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    _make_test_photo(root / "2026-01" / "p.jpg")
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "by_person").mkdir()
    # A cluster folder replaced with a symlink to an external directory must
    # not make ensure_link() write a link somewhere outside the archive.
    (root / "by_person" / "cluster_000").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()

    try:
        bpi.run_people_index(root, config=cfg, dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    assert not list(outside.glob("*.jpg"))


def test_people_metadata_symlink_cannot_modify_outside_file(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    _make_test_photo(root / "2026-01" / "p.jpg")
    outside = tmp_path / "outside.json"
    outside.write_text("unrelated data")
    # An atomic-write helper must refuse to follow a pre-existing symlink at
    # its own ".tmp" staging path.
    (root / "cluster_centroids.json.tmp").symlink_to(outside)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()

    try:
        bpi.run_people_index(root, config=cfg, dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    assert outside.read_text() == "unrelated data"


# --- an incomplete/failed run must never be mistaken for proof that names ---
# --- or links should be erased -----------------------------------------------


def test_incomplete_detector_scan_does_not_remove_previous_links(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    photo1 = root / "2026-01" / "a.jpg"
    _make_test_photo(photo1)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()
    bpi.run_people_index(root, config=cfg, dry_run=False)
    old_link = next((root / "by_person").rglob("*.jpg"))

    (root / "face_cache.pkl").unlink(missing_ok=True)

    def unavailable(*a, **kw):
        raise RuntimeError("detector temporarily unavailable")

    monkeypatch.setattr(bpi, "extract_faces_for_photo", unavailable)
    try:
        bpi.run_people_index(root, config=cfg, dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    assert old_link.exists() and old_link.samefile(photo1)


def test_corrupt_names_backup_failure_preserves_original(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    _make_test_photo(root / "2026-01" / "a.jpg")
    names = root / "people_names.json"
    original = b'{"cluster_000":"precious manually entered name"'
    names.write_bytes(original)
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])

    def no_backup(*a, **kw):
        raise OSError("simulated backup write failure")

    monkeypatch.setattr(bpi.shutil, "copyfile", no_backup)
    cfg = ToolkitConfig()
    try:
        bpi.run_people_index(root, config=cfg, dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    # If the backup itself couldn't be written, the corrupt-but-precious
    # original must be left untouched rather than overwritten by a fresh,
    # empty names map.
    assert names.read_bytes() == original


def test_stale_manifest_does_not_delete_user_replacement_with_second_hardlink(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    _make_test_photo(root / "2026-01" / "a.jpg")
    monkeypatch.setattr(bpi, "extract_faces_for_photo", lambda p, model="hog": [_fake_face_entry(p)])
    cfg = ToolkitConfig()
    bpi.run_people_index(root, config=cfg, dry_run=False)
    link = next((root / "by_person").rglob("*.jpg"))

    link.unlink()
    outside = tmp_path / "unrelated.jpg"
    outside.write_bytes(b"unrelated data")
    os.link(outside, link)
    # st_nlink > 1 alone is not proof this is still the tool's managed photo
    # -- the user could have replaced it with their own file that happens to
    # be hard-linked elsewhere too.
    (root / "people_names.json").write_text('{"cluster_000":"Alice"}')
    bpi.run_people_index(root, config=cfg, dry_run=False)

    assert link.exists() and link.samefile(outside)


def test_manifest_path_outside_archive_is_never_removed(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"unrelated data")
    other = tmp_path / "other.jpg"
    os.link(outside, other)
    # A manifest listing a path outside this archive's own by_person/ folder
    # must never be trusted for cleanup, regardless of how it got there.
    (root / bpi.MANIFEST_FILENAME).write_text(json.dumps([str(outside)]))
    cfg = ToolkitConfig()

    try:
        bpi.run_people_index(root, config=cfg, dry_run=False)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass

    assert outside.read_bytes() == b"unrelated data"
