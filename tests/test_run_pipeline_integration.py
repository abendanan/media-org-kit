"""End-to-end tests for organize_media.py's run_pipeline(): crash/interrupt
recovery, dedup-index trust and reconciliation against disk, symlink/path
guards, idempotent reimports, and contact-sheet/audit output. All media is
synthetic, generated under tmp_path.
"""

import csv
import json
import os
import shutil

import pytest
from PIL import Image, ImageFile

import organize_media
from config import ToolkitConfig
from organize_media import (
    DEDUP_INDEX_FILENAME,
    DEDUP_JOURNAL_FILENAME,
    compute_sha256,
    run_pipeline,
    save_dedup_index,
)


def test_dry_run_logs_use_platform_temporary_directory(tmp_path, monkeypatch):
    # Use the OS-selected temporary directory rather than a POSIX-only path.
    platform_temp = tmp_path / "platform-temp"
    monkeypatch.setattr(organize_media.tempfile, "gettempdir", lambda: str(platform_temp))
    output_dir = tmp_path / "organized"
    logger, log_path = organize_media.setup_logging(dry_run=True, output_dir=output_dir)
    try:
        assert log_path.parent == platform_temp / "photo-organizer-logs"
        assert log_path.is_file()
        assert not output_dir.exists()
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def _make_test_photo(path, color=(255, 0, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="JPEG")


def _make_sized_photo(path, size, color=(200, 50, 50)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")


def _organized_photo_files(output_dir):
    return [
        p
        for p in output_dir.rglob("*.jpg")
        if "_quarantine" not in p.parts
        and "_blur_review" not in p.parts
        and "_duplicates_whatsapp" not in p.parts
        and "by_person" not in p.parts
    ]


def _apply_or_refuse(src, out, **kw):
    """For a deliberately unsafe/malicious input, a clean refusal is an
    acceptable outcome alongside a safe no-op -- what must never happen is
    silent data loss or writing outside the archive."""
    try:
        run_pipeline(dry_run=False, source_dirs=[src], output_dir=out, skip_faces=True, **kw)
    except (ValueError, SystemExit, OSError, RuntimeError):
        pass


def test_sharpen_failure_does_not_abort_run_or_lose_archive_entry(tmp_path, monkeypatch):
    # The optional blur-review sharpening step runs after the file has
    # already been moved into the archive. If it raises, that move -- and
    # the dedup index entry for it -- must not be lost, and the whole run
    # must not abort.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "blurry.jpg")  # solid color -> near-zero Laplacian variance -> "blurry"

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated sharpening crash")

    monkeypatch.setattr(organize_media, "gentle_face_aware_sharpen_if_improved", _boom)

    run_pipeline(
        dry_run=False,
        source_dirs=[photos_dir],
        output_dir=output_dir,
        skip_faces=True,
        config=ToolkitConfig(),
    )

    moved_files = [
        p for p in output_dir.rglob("*.jpg") if "_blur_review" not in p.parts
    ]
    assert len(moved_files) == 1  # the file was still moved despite the crash

    index_data = json.loads((output_dir / DEDUP_INDEX_FILENAME).read_text(encoding="utf-8"))
    assert len(index_data["entries"]) == 1  # ...and still correctly indexed


def test_interruption_after_move_before_journal_is_recoverable(tmp_path, monkeypatch):
    # If the journal entry were only written after shutil.move (and, for
    # blurry photos, after the optional sharpening step) returned, a
    # crash/interrupt landing right after a successful move but before that
    # bookkeeping ran would leave no durable record of the move at all, so a
    # reimport on the next run would duplicate the file.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    original_bytes = source.read_bytes()

    real_move = shutil.move

    def interrupted_move(*args, **kwargs):
        real_move(*args, **kwargs)
        raise KeyboardInterrupt("simulated interruption after a successful move")

    monkeypatch.setattr(organize_media.shutil, "move", interrupted_move)
    with pytest.raises(KeyboardInterrupt):
        run_pipeline(
            dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
            skip_faces=True, config=ToolkitConfig(),
        )
    monkeypatch.undo()

    source.write_bytes(original_bytes)  # simulate re-running against the same source material
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(_organized_photo_files(output_dir)) == 1


def test_modified_archived_file_does_not_suppress_reimport(tmp_path):
    # Overwriting an archived file with different bytes must not let the
    # stale recorded hash keep vouching for it -- reimporting the true
    # original content must not be silently skipped as "already archived"
    # when no genuine copy survives.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source, color=(10, 20, 30))
    original_bytes = source.read_bytes()

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    archived = _organized_photo_files(output_dir)[0]
    _make_test_photo(archived, color=(200, 100, 50))  # simulate an in-place edit
    source.write_bytes(original_bytes)  # re-present the true original for reimport

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert any(
        f.read_bytes() == original_bytes for f in _organized_photo_files(output_dir)
    )


def test_archive_relocation_does_not_duplicate_photo(tmp_path):
    # If dedup index entries stored an absolute dest baked in at write time,
    # relocating/renaming the whole output directory would make every
    # entry's dest look "missing", wiping the entire index and causing a
    # full reimport/duplication on the next run.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    original_bytes = source.read_bytes()

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    relocated_dir = tmp_path / "relocated"
    output_dir.rename(relocated_dir)
    source.write_bytes(original_bytes)  # re-present the same source material

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=relocated_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(_organized_photo_files(relocated_dir)) == 1


def test_quarantined_exact_match_cannot_suppress_normal_timeline_photo(tmp_path):
    # Cross-run exact-dup matching must know whether the already-archived
    # copy is canonical (on the YYYY-MM timeline) or just sitting in
    # quarantine. A screenshot archived (quarantined) in run 1 must not
    # silently suppress a normal reimport of the same bytes in run 2 via
    # skip_already_in_archive -- no canonical copy exists on the timeline at
    # all.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    screenshot = photos_dir / "Screenshot_20220102_123456.jpg"
    _make_test_photo(screenshot)
    original_bytes = screenshot.read_bytes()

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    assert not _organized_photo_files(output_dir)  # quarantined, not on the timeline

    (photos_dir / "IMG_20220102_123456.jpg").write_bytes(original_bytes)
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert _organized_photo_files(output_dir)  # the normal photo reached the timeline


def test_invalid_journal_hash_is_recovered_not_crash(tmp_path):
    # A journal entry with an invalid phash/dhash must not reach the
    # in-memory index unvalidated -- it must be dropped/recovered rather
    # than crashing the run much later wherever it's first used as a hash.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "IMG_20220102_123456.jpg")
    archived = output_dir / "2022-01" / "existing.jpg"
    _make_test_photo(archived, color=(5, 6, 7))
    entry = {
        "sha256": compute_sha256(archived),
        "dest": str(archived),
        "phash": "nothex",
        "dhash": "nothex",
    }
    (output_dir / DEDUP_JOURNAL_FILENAME).write_text(json.dumps(entry) + "\n", encoding="utf-8")

    run_pipeline(
        dry_run=True, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )  # must not raise


def test_truncated_jpeg_not_classified_as_normal_photo(tmp_path, monkeypatch):
    # A JPEG's dimensions live in a header block that appears before the
    # entropy-coded scan data, so Image.open(...).size can succeed even on a
    # file truncated well before the end -- only a full decode (.load())
    # raises. A truncated file must not be sorted onto the timeline as if it
    # were a normal, valid photo.
    import numpy as np

    # Some third-party library imported elsewhere in the test session (e.g.
    # face_recognition, via test_people_index.py) flips this PIL-wide flag
    # to True as an import side effect, which would make Pillow tolerate the
    # truncation below and make this test's own fixture-sanity-check
    # unreliable depending on test order. Reset it for this test regardless.
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)

    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    bad = photos_dir / "bad.jpg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    # Random noise (unlike a solid color) doesn't compress away to nothing,
    # so truncating it leaves real missing scan data to decode.
    arr = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype="uint8")
    Image.fromarray(arr).save(bad, format="JPEG")
    bad.write_bytes(bad.read_bytes()[:800])
    with Image.open(bad) as im, pytest.raises(OSError):
        im.load()  # confirms the fixture is genuinely truncated

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert not _organized_photo_files(output_dir)


def test_exact_duplicate_prefers_normal_photo_over_screenshot(tmp_path):
    # Among exact byte-identical duplicates, the kept "original" must not
    # just be whichever sorts first by path -- a normal photo must win over
    # a Screenshot-named copy of the same bytes, even if the screenshot's
    # path happens to sort first.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    screenshot_path = photos_dir / "a" / "Screenshot_20220102_123456.jpg"
    normal_path = photos_dir / "z" / "IMG_20220102_123456.jpg"
    _make_test_photo(screenshot_path, color=(10, 20, 30))
    normal_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(screenshot_path, normal_path)  # byte-identical copy

    run_pipeline(
        dry_run=False,
        source_dirs=[photos_dir],
        output_dir=output_dir,
        skip_faces=True,
        config=ToolkitConfig(),
    )

    sort_ym_files = _organized_photo_files(output_dir)
    assert len(sort_ym_files) == 1
    assert "Screenshot" not in sort_ym_files[0].name


def test_cross_run_near_dup_flags_better_incoming_for_review_instead_of_dropping_it(tmp_path):
    # A higher-quality incoming photo that near-duplicates an already-
    # archived lower-quality copy must not be silently quarantined as "just
    # a duplicate" -- and the archived copy must never be silently replaced
    # either. Both copies stay on the normal timeline; the audit flags the
    # incoming copy as the suggested preferred one, advisory only.
    output_dir = tmp_path / "organized"

    batch1_dir = tmp_path / "batch1"
    small_path = batch1_dir / "small.jpg"
    _make_sized_photo(small_path, (60, 60))
    run_pipeline(
        dry_run=False, source_dirs=[batch1_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    archived_files = _organized_photo_files(output_dir)
    assert len(archived_files) == 1
    archived_path = archived_files[0]

    batch2_dir = tmp_path / "batch2"
    big_path = batch2_dir / "big.jpg"
    _make_sized_photo(big_path, (600, 600))
    run_pipeline(
        dry_run=False, source_dirs=[batch2_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    # The archived (lower-quality) original must be untouched...
    assert archived_path.exists()
    # ...and the better incoming copy must land on the normal timeline too,
    # not be quarantined or silently dropped as "just a duplicate".
    organized_files = _organized_photo_files(output_dir)
    assert len(organized_files) == 2
    assert not (output_dir / "_quarantine" / "better_than_archived").exists()
    dup_bucket = output_dir / "_duplicates_whatsapp"
    assert not any(dup_bucket.glob("*.jpg"))

    # The audit must flag the incoming copy as the suggested preferred copy
    # over the archived one, advisory only -- and both photos must be
    # unambiguously locatable by their final paths.
    audit_text = (output_dir / "pipeline_audit.csv").read_text(encoding="utf-8")
    assert "near_duplicate_of=" in audit_text
    assert "suggested as the preferred copy" in audit_text
    assert str(archived_path) in audit_text


def test_within_run_near_duplicates_both_stay_on_normal_timeline(tmp_path):
    # Near-duplicate detection is review-only: both photos must land on the
    # normal YYYY-MM timeline, never a quarantine/duplicate bucket -- the
    # finding is only ever advisory.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_sized_photo(photos_dir / "small.jpg", (60, 60))
    _make_sized_photo(photos_dir / "big.jpg", (600, 600))

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(_organized_photo_files(output_dir)) == 2
    assert not (output_dir / "_duplicates_whatsapp").exists()

    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sort_ym_rows = [r for r in rows if r["action"] == "sort_ym"]
    assert len(sort_ym_rows) == 2
    flagged = [r for r in sort_ym_rows if "near_duplicate_of" in r["detail"]]
    assert len(flagged) == 1
    assert "review-only" in flagged[0]["detail"]
    assert "advisory only" in flagged[0]["detail"]


def test_cross_run_near_duplicate_stays_on_timeline_not_quarantined(tmp_path):
    # Same review-only guarantee across successive imports: a near-duplicate
    # of an already-archived (and not obviously better) photo must still be
    # sorted normally, not dropped into _duplicates_whatsapp.
    output_dir = tmp_path / "organized"

    batch1_dir = tmp_path / "batch1"
    _make_sized_photo(batch1_dir / "orig.jpg", (600, 600))
    run_pipeline(
        dry_run=False, source_dirs=[batch1_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    assert len(_organized_photo_files(output_dir)) == 1

    batch2_dir = tmp_path / "batch2"
    # Same resolution as the archived copy (not "better"), so this used to
    # be auto-quarantined as a "compressed duplicate".
    _make_sized_photo(batch2_dir / "resend.jpg", (600, 600), color=(199, 50, 50))
    run_pipeline(
        dry_run=False, source_dirs=[batch2_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(_organized_photo_files(output_dir)) == 2
    assert not (output_dir / "_duplicates_whatsapp").exists()

    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    flagged = [r for r in rows if r["action"] == "sort_ym" and "near_duplicate_of" in r["detail"]]
    assert len(flagged) == 1


def test_near_duplicate_audit_reference_resolves_with_parens_in_path(tmp_path):
    # The post-loop pass that resolves a same-batch near-duplicate reference
    # to its final dest must work even when a path along the way contains
    # parentheses -- a regex scoped to "no ( or )" would silently leave the
    # reference unresolved (pointing at a stale, now-moved-away source path)
    # instead of raising, so this has to be checked by content, not just by
    # "did it crash".
    photos_dir = tmp_path / "incoming (2026)"
    output_dir = tmp_path / "organized"
    _make_sized_photo(photos_dir / "small (1).jpg", (60, 60))
    _make_sized_photo(photos_dir / "big (1).jpg", (600, 600))

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    audit_path = output_dir / "pipeline_audit.csv"
    with audit_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    flagged = [r for r in rows if "near_duplicate_of" in r["detail"]]
    assert len(flagged) == 1
    referenced = flagged[0]["detail"].split("near_duplicate_of=", 1)[1].split(" (", 1)[0]
    # The reference must point at the counterpart's real, still-existing
    # final path -- not the pre-move source path under "incoming (2026)".
    assert os.path.exists(referenced)
    assert "incoming (2026)" not in referenced

    # The atomic-replace temp file must never be left behind.
    assert not list(output_dir.glob("pipeline_audit.csv.tmp"))


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "regular"])
def test_audit_reference_staging_preserves_existing_files(tmp_path, kind):
    # An existing predictable staging name may belong to a user or alias
    # an original photo; the audit rewrite must create its own file safely.
    photos_dir = tmp_path / "incoming (2026)"
    output_dir = tmp_path / "organized"
    output_dir.mkdir()
    _make_sized_photo(photos_dir / "small.jpg", (60, 60))
    _make_sized_photo(photos_dir / "big.jpg", (600, 600))
    protected = tmp_path / "original.jpg"
    _make_test_photo(protected)
    before = protected.read_bytes()
    staging = output_dir / "pipeline_audit.csv.tmp"
    if kind == "regular":
        staging.write_bytes(before)
    else:
        try:
            if kind == "symlink":
                staging.symlink_to(protected)
            else:
                os.link(protected, staging)
        except OSError:
            pytest.skip(f"{kind} not supported")
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    assert protected.read_bytes() == before
    assert staging.read_bytes() == before
    if kind == "symlink":
        assert staging.is_symlink()
    assert not list(output_dir.glob(".pipeline_audit-*.tmp"))
    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    row = next(r for r in rows if "near_duplicate_of=" in r["detail"])
    assert os.path.exists(row["detail"].split("near_duplicate_of=", 1)[1].split(" (", 1)[0])


def test_near_duplicate_review_sheet_is_side_by_side(tmp_path):
    # The near-duplicate contact sheet entry must carry both photos
    # (SheetEntry.image_path_b), not just the one visually "losing".
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_sized_photo(photos_dir / "small.jpg", (60, 60))
    _make_sized_photo(photos_dir / "big.jpg", (600, 600))

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, contact_sheets=True, config=ToolkitConfig(),
    )

    sheets = list((output_dir / "_review_sheets").glob("sheet_near_duplicates_*.jpg"))
    assert len(sheets) == 1


def test_detect_faces_off_by_default_marks_face_count_not_checked(tmp_path):
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "photo.jpg")

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert "faces=not checked" in rows[0]["detail"]


def test_detect_faces_flag_runs_haar_and_labels_estimate(tmp_path):
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "photo.jpg")  # solid color -> no real face

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=False, detect_faces=True, config=ToolkitConfig(),
    )

    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert "faces=0 (estimate)" in rows[0]["detail"]


def test_date_conflict_is_recorded_in_audit_without_correcting_the_date(tmp_path):
    # A filename date that disagrees with a valid EXIF date must be surfaced
    # in the audit, while the EXIF-selected date itself is left untouched.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    path = photos_dir / "IMG_20200103_112731.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    from PIL import ExifTags

    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    exif_ifd[36867] = "2021:03:04 05:06:07"  # DateTimeOriginal, disagrees with filename
    exif[ExifTags.IFD.Exif] = exif_ifd
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(path, format="JPEG", exif=exif)

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    with (output_dir / "pipeline_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["date"].startswith("2021-03-04")  # EXIF date wins, untouched
    assert "date_conflict=" in rows[0]["detail"]
    assert "2020-01-03" in rows[0]["detail"]


def test_rebuild_excludes_review_sheets_and_blur_review_artifacts(tmp_path):
    # Generated derivative media (contact sheets, sharpened blur-review
    # copies) must not pollute the dedup index when it's rebuilt from disk.
    import logging

    from organize_media import rebuild_dedup_index_from_output

    output_dir = tmp_path / "organized"
    _make_test_photo(output_dir / "2026-01" / "photo.jpg")
    _make_test_photo(output_dir / "_review_sheets" / "sheet_blurry_p1.jpg")
    _make_test_photo(output_dir / "_blur_review" / "sharpened.jpg")

    entries = rebuild_dedup_index_from_output(output_dir, logging.getLogger("test"))
    assert len(entries) == 1
    assert entries[0]["dest"].endswith("photo.jpg")


def test_applied_quarantine_contact_sheet_references_post_move_file(tmp_path):
    # In --apply mode, by the time contact sheets are rendered every source
    # file has already moved. Sheets built from screenshot/quarantine/
    # near-dup/mtime buckets must reference the post-move destination, not
    # the (now-gone) original source path.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    test_color = (10, 20, 30)
    _make_test_photo(photos_dir / "Screenshot_20220102_123456.jpg", color=test_color)

    run_pipeline(
        dry_run=False,
        source_dirs=[photos_dir],
        output_dir=output_dir,
        skip_faces=True,
        contact_sheets=True,
        config=ToolkitConfig(),
    )

    quarantined = list((output_dir / "_quarantine" / "screenshots").glob("*.jpg"))
    assert len(quarantined) == 1
    assert not (photos_dir / "Screenshot_20220102_123456.jpg").exists()  # really moved

    sheet_path = next((output_dir / "_review_sheets").glob("sheet_quarantine_*.jpg"))
    with Image.open(sheet_path) as sheet_im:
        # The 32x32 source thumbnail is pasted centered in the first
        # (pad=12, header_h=42) 260x200 tile, i.e. around (126..158, 138..170).
        # If the sheet tried to re-open the already-moved source, no
        # thumbnail is pasted there at all -- just the plain dark tile
        # background -- instead of (a JPEG-compressed) test_color.
        sampled = sheet_im.getpixel((140, 150))
    assert sum(abs(a - b) for a, b in zip(sampled, test_color)) < 40


def test_heif_extension_is_recognized_as_photo():
    # .heif must be in the organizer's PHOTO_EXTS (build_people_index.py
    # already accepts it) or a .heif file is silently skip_non_media'd.
    assert ".heif" in organize_media.PHOTO_EXTS


def test_undecodable_photo_is_flagged_unreadable_not_silently_sorted(tmp_path):
    # A byte-readable but undecodable "photo" must not be silently
    # classified/sorted into sort_ym -- it should be flagged for manual
    # review instead.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    bad_path = photos_dir / "bad.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"this is not image data, just garbage bytes")

    run_pipeline(
        dry_run=True, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    audit_text = (output_dir / "pipeline_audit.csv").read_text(encoding="utf-8")
    assert "skip_undecodable" in audit_text
    assert "sort_ym" not in audit_text


def test_sharpen_returns_false_when_cv2_imwrite_fails(tmp_path, monkeypatch):
    # cv2.imwrite()'s return value must be checked -- otherwise a failed
    # write (e.g. an unsupported output format/codec) is reported as a
    # successful sharpen.
    import numpy as np

    src = tmp_path / "src.jpg"
    arr = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype="uint8")
    Image.fromarray(arr).save(src, format="JPEG")
    dst = tmp_path / "dst.jpg"

    monkeypatch.setattr(organize_media.cv2, "imwrite", lambda *a, **k: False)
    result = organize_media.gentle_face_aware_sharpen_if_improved(src, dst, None, 0.0)
    assert result is False


def test_zero_sheet_cols_does_not_crash(tmp_path):
    # --sheet-cols 0 must not cause a ZeroDivisionError in
    # render_contact_sheets.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "blurry.jpg")  # solid color -> "blurry" sheet bucket

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, contact_sheets=True, sheet_cols=0, config=ToolkitConfig(),
    )
    # Reaching here without raising ZeroDivisionError is the point of this test.


def test_identical_source_dirs_overlap_is_rejected(tmp_path):
    # The overlap guard must check every pair of sources against each other,
    # not just each source against --output-dir.
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    output_dir = tmp_path / "organized"
    with pytest.raises(SystemExit):
        run_pipeline(
            dry_run=True, source_dirs=[shared_dir, shared_dir],
            output_dir=output_dir, skip_faces=True, config=ToolkitConfig(),
        )


def test_nested_source_dirs_overlap_is_rejected(tmp_path):
    outer_dir = tmp_path / "outer"
    inner_dir = outer_dir / "inner"
    inner_dir.mkdir(parents=True)
    output_dir = tmp_path / "organized"
    with pytest.raises(SystemExit):
        run_pipeline(
            dry_run=True, source_dirs=[outer_dir, inner_dir],
            output_dir=output_dir, skip_faces=True, config=ToolkitConfig(),
        )


def test_third_of_three_source_dirs_overlapping_first_is_still_caught(tmp_path):
    # A pairwise check across N sources must not stop at the first pair --
    # only the 1st and 3rd overlap here, with a distinct 2nd in between.
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    distinct_dir = tmp_path / "distinct"
    distinct_dir.mkdir()
    output_dir = tmp_path / "organized"
    with pytest.raises(SystemExit):
        run_pipeline(
            dry_run=True, source_dirs=[shared_dir, distinct_dir, shared_dir],
            output_dir=output_dir, skip_faces=True, config=ToolkitConfig(),
        )


def test_multiple_disjoint_source_dirs_are_all_scanned(tmp_path):
    # Random noise (unlike a solid color) doesn't collapse to the same
    # perceptual hash, so these two photos won't be flagged as near-duplicates
    # of each other.
    import numpy as np

    source_a = tmp_path / "source_a"
    source_b = tmp_path / "source_b"
    source_a.mkdir(parents=True)
    source_b.mkdir(parents=True)
    arr_a = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype="uint8")
    arr_b = np.random.default_rng(2).integers(0, 255, (64, 64, 3), dtype="uint8")
    Image.fromarray(arr_a).save(source_a / "IMG_20220102_123456.jpg", format="JPEG")
    Image.fromarray(arr_b).save(source_b / "IMG_20220103_123456.jpg", format="JPEG")
    output_dir = tmp_path / "organized"

    run_pipeline(
        dry_run=False, source_dirs=[source_a, source_b], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    organized = _organized_photo_files(output_dir)
    assert len(organized) == 2
    assert not (source_a / "IMG_20220102_123456.jpg").exists()  # moved, not copied
    assert not (source_b / "IMG_20220103_123456.jpg").exists()


def test_previous_audit_csv_is_archived_not_overwritten(tmp_path):
    # pipeline_audit.csv is rewritten from scratch on every run, so without
    # archiving it first, a second run would silently erase the first run's
    # entire audit trail.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    _make_test_photo(photos_dir / "first.jpg")

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    first_run_audit = (output_dir / "pipeline_audit.csv").read_text(encoding="utf-8")
    assert "first.jpg" in first_run_audit

    _make_test_photo(photos_dir / "second.jpg", color=(0, 255, 0))
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    second_run_audit = (output_dir / "pipeline_audit.csv").read_text(encoding="utf-8")
    assert "second.jpg" in second_run_audit

    history_dir = output_dir / "_audit_history"
    archived = list(history_dir.glob("pipeline_audit_*.csv"))
    assert len(archived) == 1
    assert "first.jpg" in archived[0].read_text(encoding="utf-8")


def test_audit_history_survives_same_second_timestamp_collisions(tmp_path):
    # The archived filename is keyed by pipeline_audit.csv's own mtime
    # (second resolution), so two runs completing within the same clock
    # second would otherwise collide on the same archived filename -- the
    # second archive attempt must not be silently skipped (which would
    # delete that run's report the next time pipeline_audit.csv is
    # overwritten) just because the first archive already claimed that name.
    photos_dir = tmp_path / "incoming"
    output_dir = tmp_path / "organized"
    colliding_mtime = 1700000000  # forced onto every run's CSV to simulate same-second runs

    for i in range(3):
        _make_test_photo(photos_dir / f"photo{i}.jpg", color=(i * 30, 50, 100))
        run_pipeline(
            dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
            skip_faces=True, config=ToolkitConfig(),
        )
        os.utime(output_dir / "pipeline_audit.csv", (colliding_mtime, colliding_mtime))

    history_dir = output_dir / "_audit_history"
    archived = sorted(history_dir.glob("pipeline_audit_*.csv"))
    # Both earlier runs (0 and 1) must have survived as distinct files, even
    # though their archived names would otherwise collide.
    assert len(archived) == 2
    archived_contents = [p.read_text(encoding="utf-8") for p in archived]
    assert any("photo0.jpg" in c for c in archived_contents)
    assert any("photo1.jpg" in c for c in archived_contents)
    current_audit = (output_dir / "pipeline_audit.csv").read_text(encoding="utf-8")
    assert "photo2.jpg" in current_audit


# --- symlinked output locations must never let a write escape the archive ---


def test_symlinked_output_subdirectory_cannot_escape_archive(tmp_path):
    photos_dir, output_dir, outside = tmp_path / "src", tmp_path / "out", tmp_path / "outside"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    output_dir.mkdir()
    outside.mkdir()
    # A YYYY-MM destination folder replaced with a symlink to an external
    # directory must not make the move land outside the archive.
    (output_dir / "2022-01").symlink_to(outside, target_is_directory=True)

    _apply_or_refuse(photos_dir, output_dir)

    assert source.exists() and not list(outside.glob("*.jpg"))


def test_source_symlink_not_moved_into_archive(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    external = tmp_path / "external" / "original.jpg"
    _make_test_photo(external)
    photos_dir.mkdir()
    link = photos_dir / "IMG_20220102_123456.jpg"
    link.symlink_to(external)
    before = external.read_bytes()

    _apply_or_refuse(photos_dir, output_dir)

    assert external.read_bytes() == before
    assert link.is_symlink(), "a source symlink must not be moved as if it were the real photo"
    assert not any(p.is_symlink() for p in output_dir.rglob("*.jpg")) if output_dir.exists() else True


def test_direct_config_cannot_bypass_path_guard(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    # A ToolkitConfig built directly in Python (bypassing load_config's own
    # validation) must still be rejected by the same guard at run_pipeline time.
    cfg = ToolkitConfig()
    cfg.naming.folder_format = ".."

    _apply_or_refuse(photos_dir, output_dir, config=cfg)

    assert source.exists()
    assert not list(tmp_path.glob("*.jpg"))


def test_rendered_separator_cannot_create_unintended_hierarchy(tmp_path):
    # strftime "%D" itself expands to a slash-separated date on Linux, even
    # though the raw pattern contains no separator character.
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    cfg = ToolkitConfig()
    cfg.naming.folder_format = "%D"

    _apply_or_refuse(photos_dir, output_dir, config=cfg)

    assert source.exists(), "an invalid rendered path component must be rejected before any move"


def test_output_audit_symlink_cannot_clobber_external_file(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    _make_test_photo(photos_dir / "IMG_20220102_123456.jpg")
    output_dir.mkdir()
    external = tmp_path / "unrelated.txt"
    external.write_bytes(b"unrelated user file")
    (output_dir / "pipeline_audit.csv").symlink_to(external)

    _apply_or_refuse(photos_dir, output_dir)

    assert external.read_bytes() == b"unrelated user file"


def test_index_temp_symlink_cannot_clobber_external_file(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    _make_test_photo(photos_dir / "IMG_20220102_123456.jpg")
    output_dir.mkdir()
    external = tmp_path / "unrelated.txt"
    external.write_bytes(b"unrelated user file")
    (output_dir / (DEDUP_INDEX_FILENAME + ".tmp")).symlink_to(external)

    _apply_or_refuse(photos_dir, output_dir)

    assert external.read_bytes() == b"unrelated user file"


# --- recovery and no-clobber: inputs can change, or a disk operation can ----
# --- fail, partway through a run ---------------------------------------------


def test_destination_appearing_after_plan_is_not_overwritten(tmp_path, monkeypatch):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    original_bytes = source.read_bytes()
    unrelated = b"unrelated file appeared after destination planning"

    real_append = organize_media._append_journal_entry
    created = []

    def append_then_inject(path, entry):
        real_append(path, entry)
        if not created:
            # Simulate something else creating the planned destination in the
            # narrow window between planning it and actually moving the file.
            dest = output_dir / entry["dest"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(unrelated)
            created.append(dest)

    monkeypatch.setattr(organize_media, "_append_journal_entry", append_then_inject)

    _apply_or_refuse(photos_dir, output_dir)

    assert created, "fixture must inject the conflict for this test to be meaningful"
    assert created[0].read_bytes() == unrelated
    archived = _organized_photo_files(output_dir)
    assert (source.exists() and source.read_bytes() == original_bytes) or any(
        f.read_bytes() == original_bytes for f in archived
    )


def test_failed_move_intent_is_not_mistaken_for_completed_import(tmp_path, monkeypatch):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    original_bytes = source.read_bytes()

    with monkeypatch.context() as patch:
        def fail_move(*args, **kwargs):
            raise OSError("simulated move failure before touching the file")

        patch.setattr(organize_media.shutil, "move", fail_move)
        _apply_or_refuse(photos_dir, output_dir)

    assert source.read_bytes() == original_bytes
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    archived = _organized_photo_files(output_dir)
    assert any(f.read_bytes() == original_bytes for f in archived)
    assert len(archived) == 1


def test_source_changed_after_scan_does_not_commit_false_digest(tmp_path, monkeypatch):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)

    real_scan = organize_media.scan_media
    changed = []

    def scan_then_change(*a, **kw):
        # The file changes on disk after it was scanned/hashed but before
        # the move -- the committed record must reflect what was actually
        # moved, not a digest of content that no longer exists there.
        result = real_scan(*a, **kw)
        _make_test_photo(source, color=(7, 77, 177))
        changed.append(source.read_bytes())
        return result

    monkeypatch.setattr(organize_media, "scan_media", scan_then_change)
    _apply_or_refuse(photos_dir, output_dir)

    assert changed
    archived = _organized_photo_files(output_dir)
    assert (source.exists() and source.read_bytes() == changed[0]) or any(
        f.read_bytes() == changed[0] for f in archived
    )
    index_path = output_dir / DEDUP_INDEX_FILENAME
    if index_path.exists():
        for entry in json.loads(index_path.read_text(encoding="utf-8"))["entries"]:
            dest = output_dir / entry["dest"]
            if dest.is_file():
                assert compute_sha256(dest) == entry["sha256"]


def test_bad_utf8_journal_is_recoverable(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    archived = output_dir / "2022-01" / "existing.jpg"
    archived.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, archived)
    save_dedup_index(
        output_dir / DEDUP_INDEX_FILENAME,
        organize_media.rebuild_dedup_index_from_output(output_dir, organize_media.logging.getLogger("test")),
    )
    # A journal file that fails to even decode as UTF-8 must not crash the
    # run -- it should be treated as unreadable and skipped.
    (output_dir / DEDUP_JOURNAL_FILENAME).write_bytes(b'{"sha256": "\xff')

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(list((output_dir / "2022-01").glob("*.jpg"))) == 1


def test_valid_hex_wrong_shape_hash_does_not_crash(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    _make_test_photo(photos_dir / "IMG_20220102_123456.jpg", color=(42, 42, 42))
    archived = output_dir / "2022-01" / "existing.jpg"
    _make_test_photo(archived, color=(12, 12, 12))
    # hex_to_hash() accepts a valid-looking 4x4 hash, but comparing it
    # against the pipeline's normal 64-bit hashes raises TypeError, not
    # ValueError -- the comparison must tolerate a legacy hash of a
    # different bit-shape instead of crashing.
    save_dedup_index(output_dir / DEDUP_INDEX_FILENAME, [
        {
            "sha256": compute_sha256(archived), "dest": "2022-01/existing.jpg",
            "phash": "0000", "dhash": "0000", "canonical": True,
        }
    ])

    run_pipeline(
        dry_run=True, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert (output_dir / "pipeline_audit.csv").exists()


def test_stale_journal_cannot_override_valid_canonical_record(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    archived = output_dir / "2022-01" / "existing.jpg"
    archived.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, archived)
    digest = compute_sha256(archived)
    save_dedup_index(output_dir / DEDUP_INDEX_FILENAME, [
        {"sha256": digest, "dest": "2022-01/existing.jpg", "canonical": True}
    ])
    # Same digest, but this journal entry describes a second, interrupted
    # operation whose destination was never actually created -- it must not
    # be allowed to override the valid canonical record for the same bytes.
    (output_dir / DEDUP_JOURNAL_FILENAME).write_text(
        json.dumps({
            "sha256": digest, "dest": "_quarantine/screenshots/never-created.jpg",
            "canonical": False,
        }) + "\n",
        encoding="utf-8",
    )

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(list((output_dir / "2022-01").glob("*.jpg"))) == 1


# --- additional reimport categories and old/legacy index state --------------


def test_legacy_absolute_entry_in_other_archive_is_not_trusted(tmp_path):
    photos_dir, output_dir, other_archive = tmp_path / "src", tmp_path / "out", tmp_path / "old"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    archived = other_archive / "2022-01" / "existing.jpg"
    archived.parent.mkdir(parents=True)
    shutil.copy2(source, archived)
    # A legacy index entry pointing at an absolute path in a DIFFERENT
    # archive entirely must not vouch for "already archived" in this one.
    save_dedup_index(output_dir / DEDUP_INDEX_FILENAME, [
        {"sha256": compute_sha256(archived), "dest": str(archived)}
    ])

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    rows = list(csv.DictReader((output_dir / "pipeline_audit.csv").open(encoding="utf-8")))
    assert rows[0]["action"] != "skip_already_in_archive"


def test_manually_added_archive_file_is_reconciled(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    # A file copied directly into the archive (outside this tool, e.g. by
    # hand or another program) was never indexed at all -- it must be
    # picked up by reconciliation rather than silently duplicated.
    archived = output_dir / "2022-01" / "existing.jpg"
    archived.parent.mkdir(parents=True)
    shutil.copy2(source, archived)
    save_dedup_index(output_dir / DEDUP_INDEX_FILENAME, [])

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(list((output_dir / "2022-01").glob("*.jpg"))) == 1


def test_repeated_screenshot_import_does_not_grow_quarantine(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "Screenshot_20220102_123456.jpg"
    _make_test_photo(source)
    original_bytes = source.read_bytes()

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )
    source.write_bytes(original_bytes)
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    assert len(list((output_dir / "_quarantine" / "screenshots").glob("*.jpg"))) == 1


def test_legacy_quarantine_match_does_not_suppress_normal_photo(tmp_path):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    source = photos_dir / "IMG_20220102_123456.jpg"
    _make_test_photo(source)
    # A legacy index entry recorded directly against a quarantine-bucket
    # destination (not just one reached via a real run) must still be
    # recognized as non-canonical and never suppress a normal reimport.
    archived = output_dir / "_quarantine" / "screenshots" / "existing.jpg"
    archived.parent.mkdir(parents=True)
    shutil.copy2(source, archived)
    save_dedup_index(output_dir / DEDUP_INDEX_FILENAME, [
        {"sha256": compute_sha256(archived), "dest": str(archived)}
    ])

    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=ToolkitConfig(),
    )

    rows = list(csv.DictReader((output_dir / "pipeline_audit.csv").open(encoding="utf-8")))
    assert rows[0]["action"] != "skip_already_in_archive"


@pytest.mark.parametrize("kind", ["whatsapp", "better_than_archived"])
def test_same_review_candidate_is_not_archived_repeatedly(tmp_path, kind):
    photos_dir, output_dir = tmp_path / "src", tmp_path / "out"
    cfg = ToolkitConfig()
    if kind == "whatsapp":
        cfg.whatsapp.quarantine_policy = "always"
        source = photos_dir / "IMG-20220102-WA0001.jpg"
        _make_test_photo(source)
        bucket = output_dir / "_quarantine" / "whatsapp"
    else:
        # A resized copy of a common original reproduces the "incoming photo
        # looks better than the archived one" rule.
        small = photos_dir / "IMG-20220102-WA0001.jpg"
        _make_sized_photo(small, (40, 40), color=(180, 40, 40))
        run_pipeline(
            dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
            skip_faces=True, config=cfg,
        )
        source = photos_dir / "IMG_20220102_123456.jpg"
        _make_sized_photo(source, (180, 180), color=(180, 40, 40))
        bucket = output_dir / "_quarantine" / "better_than_archived"

    data = source.read_bytes()
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=cfg,
    )
    # A better-copy policy may promote rather than quarantine, as long as
    # reimporting the same bytes again doesn't produce an additional copy.
    jpgs = list(output_dir.rglob("*.jpg"))
    count = sum(f.read_bytes() == data for f in jpgs)
    assert count >= 1 or source.exists()

    source.write_bytes(data)
    run_pipeline(
        dry_run=False, source_dirs=[photos_dir], output_dir=output_dir,
        skip_faces=True, config=cfg,
    )
    jpgs = list(output_dir.rglob("*.jpg"))
    assert sum(f.read_bytes() == data for f in jpgs) <= max(1, count)
