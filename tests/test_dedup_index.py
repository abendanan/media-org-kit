"""Tests for organize_media.py's persisted dedup index: rebuilding from
disk, reconciling entries against the real files they claim to describe,
and recovering a crash journal.
"""

import json
import logging
from pathlib import Path

import imagehash
from PIL import Image

from organize_media import (
    DEDUP_INDEX_FILENAME,
    DEDUP_JOURNAL_FILENAME,
    compute_sha256,
    load_or_rebuild_dedup_index,
    rebuild_dedup_index_from_output,
    save_dedup_index,
)


def _make_test_photo(path, color=(255, 0, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="JPEG")


def test_rebuild_from_empty_dir_returns_empty_list(tmp_path):
    entries = rebuild_dedup_index_from_output(tmp_path, logging.getLogger("test"))
    assert entries == []


def test_rebuild_from_nonexistent_dir_returns_empty_list(tmp_path):
    entries = rebuild_dedup_index_from_output(tmp_path / "does_not_exist", logging.getLogger("test"))
    assert entries == []


def test_rebuild_finds_real_photo_with_hashes(tmp_path):
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    entries = rebuild_dedup_index_from_output(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    entry = entries[0]
    assert "sha256" in entry
    assert "phash" in entry
    assert "dhash" in entry
    assert entry["dest"].endswith("photo.jpg")


def test_rebuild_skips_by_person_directory(tmp_path):
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    _make_test_photo(tmp_path / "by_person" / "Someone" / "2026-01__photo.jpg")
    entries = rebuild_dedup_index_from_output(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    assert "by_person" not in Path(entries[0]["dest"]).parts


def test_rebuild_ignores_non_media_files(tmp_path):
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    (tmp_path / "pipeline_audit.csv").write_text("file,action\n", encoding="utf-8")
    entries = rebuild_dedup_index_from_output(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1


def test_save_and_load_roundtrip(tmp_path):
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    entries = [{"sha256": "abc123", "dest": "/some/path.jpg", "phash": "0000000000000000", "dhash": "ffffffffffffffff"}]
    save_dedup_index(index_path, entries)
    loaded = json.loads(index_path.read_text(encoding="utf-8"))
    assert loaded["entries"] == entries


def test_load_or_rebuild_builds_fresh_index_when_missing(tmp_path):
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    assert (tmp_path / DEDUP_INDEX_FILENAME).exists()


def test_load_or_rebuild_recovers_from_corrupt_index(tmp_path):
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    (tmp_path / DEDUP_INDEX_FILENAME).write_text("{not valid json", encoding="utf-8")
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1  # self-healed by rescanning output_dir


def test_load_or_rebuild_keeps_entries_whose_dest_still_exists_and_is_unmodified(tmp_path):
    # An entry pointing at a real, still-present, unmodified file must be
    # trusted as-is.
    photo_path = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(photo_path)
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    entries_in = [{"sha256": compute_sha256(photo_path), "dest": str(photo_path)}]
    save_dedup_index(index_path, entries_in)
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert entries == entries_in


def test_load_or_rebuild_drops_entry_whose_file_was_modified(tmp_path):
    # An archived file can be overwritten with different bytes after being
    # indexed (e.g. edited in place). The stale recorded hash must not keep
    # vouching for whatever content now sits at that path -- a later
    # reimport of the true original content must not be silently skipped as
    # "already archived".
    photo_path = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(photo_path, color=(255, 0, 0))
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    save_dedup_index(index_path, [{"sha256": "not-the-real-hash", "dest": str(photo_path)}])
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert entries == []


def test_load_or_rebuild_resolves_relative_dest_against_current_output_dir(tmp_path):
    # Entries are written with a dest relative to output_dir precisely so
    # relocating/renaming the whole archive doesn't make every entry look
    # "missing" on the next run.
    photo_path = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(photo_path)
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    entries_in = [{"sha256": compute_sha256(photo_path), "dest": "2026-01/photo.jpg"}]
    save_dedup_index(index_path, entries_in)
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert entries == entries_in


def test_load_or_rebuild_drops_stale_entry_whose_dest_is_gone(tmp_path):
    # A photo can be deleted/moved/renamed outside this tool after being
    # indexed. The index must not keep reporting it as "already archived"
    # once its dest file is gone -- otherwise a reimported copy is silently
    # skipped and ends up nowhere.
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    stale_entries = [{"sha256": "deadbeef", "dest": str(tmp_path / "2026-01" / "gone.jpg")}]
    save_dedup_index(index_path, stale_entries)
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert entries == []
    # The on-disk index must also be corrected, not just the in-memory result.
    assert json.loads(index_path.read_text(encoding="utf-8"))["entries"] == []


def test_load_or_rebuild_rejects_invalid_hash_strings_and_rebuilds(tmp_path):
    # A structurally-valid-looking entry (has sha256/dest) with a non-hex
    # phash/dhash must not be trusted as-is -- it should trigger the same
    # self-healing full rebuild as a corrupt JSON file, instead of crashing
    # later wherever it's first used as a hash.
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    save_dedup_index(
        index_path,
        [
            {
                "sha256": "bogus-stale-hash",
                "dest": "/nowhere/real.jpg",
                "phash": "nothex",
                "dhash": "nothex",
            }
        ],
    )
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    assert entries[0]["sha256"] != "bogus-stale-hash"
    imagehash.hex_to_hash(entries[0]["phash"])  # must not raise
    imagehash.hex_to_hash(entries[0]["dhash"])  # must not raise


def test_dry_run_does_not_persist_index_when_missing(tmp_path):
    # A dry run must not have persistent side effects -- it should compute
    # the right in-memory answer without writing dedup_index.json to disk.
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"), dry_run=True)
    assert len(entries) == 1
    assert not (tmp_path / DEDUP_INDEX_FILENAME).exists()


def test_dry_run_does_not_persist_reconciliation_of_stale_entries(tmp_path):
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    stale_entries = [{"sha256": "deadbeef", "dest": str(tmp_path / "2026-01" / "gone.jpg")}]
    save_dedup_index(index_path, stale_entries)
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"), dry_run=True)
    assert entries == []  # correct in-memory answer...
    # ...but the on-disk file is untouched by the dry run.
    assert json.loads(index_path.read_text(encoding="utf-8"))["entries"] == stale_entries


def test_journal_recovers_entry_lost_by_a_simulated_crash(tmp_path):
    # A crash between moving a file and the periodic/final full-index flush
    # must not let that file be silently re-imported as a "new" duplicate on
    # the next run. A durable append-only journal entry (written right after
    # the move, independent of the batched full-index flush) is what the
    # next run's load should recover.
    photo_a = tmp_path / "2026-01" / "a.jpg"
    _make_test_photo(photo_a, color=(255, 0, 0))
    photo_b = tmp_path / "2026-01" / "b.jpg"
    _make_test_photo(photo_b, color=(0, 255, 0))

    sha_a = compute_sha256(photo_a)
    sha_b = compute_sha256(photo_b)
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    save_dedup_index(index_path, [{"sha256": sha_a, "dest": str(photo_a)}])

    journal_path = tmp_path / DEDUP_JOURNAL_FILENAME
    journal_path.write_text(
        json.dumps({"sha256": sha_b, "dest": str(photo_b)}) + "\n", encoding="utf-8"
    )

    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    shas = {e["sha256"] for e in entries}
    assert shas == {sha_a, sha_b}
    # Once consolidated into the real index, the journal must be cleared so a
    # later run doesn't need it to still recover this entry.
    assert not journal_path.exists()
    assert json.loads(index_path.read_text(encoding="utf-8"))["entries"] == entries


def test_load_or_rebuild_skips_invalid_journal_entry_without_crashing(tmp_path):
    # The journal must get the same structural/hash validation as the main
    # index -- otherwise an invalid journal entry (e.g. non-hex phash/dhash)
    # could silently overwrite a valid rebuilt entry for the same sha256
    # during the merge, then crash much later wherever it's first used as a
    # hash.
    photo_path = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(photo_path)
    sha = compute_sha256(photo_path)
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    save_dedup_index(
        index_path,
        [{"sha256": sha, "dest": str(photo_path), "phash": "0" * 16, "dhash": "f" * 16}],
    )

    journal_path = tmp_path / DEDUP_JOURNAL_FILENAME
    journal_path.write_text(
        json.dumps({"sha256": sha, "dest": str(photo_path), "phash": "nothex", "dhash": "nothex"}) + "\n",
        encoding="utf-8",
    )

    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    imagehash.hex_to_hash(entries[0]["phash"])  # must not raise
    imagehash.hex_to_hash(entries[0]["dhash"])  # must not raise


def test_load_or_rebuild_ignores_journal_after_fresh_rebuild(tmp_path):
    # A freshly rebuilt index already reflects the true, current state of
    # every file on disk, which supersedes anything recorded in the crash
    # journal (which only covers moves since the last full index flush, not
    # since a rebuild). Merging a stale journal record on top of a correct,
    # freshly-scanned entry for the same sha256 must not drop that entry
    # entirely instead of keeping the correct rebuilt data.
    photo_path = tmp_path / "2026-01" / "photo.jpg"
    _make_test_photo(photo_path)
    sha = compute_sha256(photo_path)

    journal_path = tmp_path / DEDUP_JOURNAL_FILENAME
    stale_dest = str(tmp_path / "2026-01" / "stale-name-that-does-not-exist.jpg")
    journal_path.write_text(
        json.dumps({"sha256": sha, "dest": stale_dest, "size_bytes": 999}) + "\n",
        encoding="utf-8",
    )

    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"))
    assert len(entries) == 1
    assert entries[0]["dest"] == "2026-01/photo.jpg"


def test_force_rebuild_ignores_existing_valid_index(tmp_path):
    index_path = tmp_path / DEDUP_INDEX_FILENAME
    save_dedup_index(index_path, [{"sha256": "stale", "dest": "/nowhere/real.jpg"}])
    _make_test_photo(tmp_path / "2026-01" / "photo.jpg")
    entries = load_or_rebuild_dedup_index(tmp_path, logging.getLogger("test"), force_rebuild=True)
    assert len(entries) == 1
    assert entries[0]["sha256"] != "stale"
