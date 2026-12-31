"""Tests for organize_media.py's near-duplicate clustering: date-pruned
candidate comparison and correctness of the quality-winner/cluster logic.
"""

from datetime import datetime
from pathlib import Path

import imagehash

from organize_media import MediaRecord, find_near_duplicate_clusters

SAME_HASH = imagehash.hex_to_hash("0000000000000000")
SAME_HASH_2 = imagehash.hex_to_hash("0000000000000001")  # distance 1 from SAME_HASH
DIFFERENT_HASH = imagehash.hex_to_hash("ffffffffffffffff")  # distance 64 from SAME_HASH


def make_rec(name: str, dt, date_source: str, phash, dhash, **overrides) -> MediaRecord:
    defaults = {
        "source": Path(f"/fake/{name}"),
        "media_type": "photo",
        "dt": dt,
        "date_source": date_source,
        "gps": None,
        "sha256": f"sha-{name}",
        "phash": phash,
        "dhash": dhash,
        "width": 1000,
        "height": 1000,
        "size_bytes": 1000,
        "is_whatsapp_any": False,
        "is_whatsapp_sent": False,
        "is_screenshot": False,
        "blur_score": None,
        "face_count": 0,
    }
    defaults.update(overrides)
    return MediaRecord(**defaults)


def test_matching_phash_and_dhash_same_day_are_clustered():
    d = datetime(2026, 1, 10, 9, 0, 0)
    a = make_rec("a.jpg", d, "exif", SAME_HASH, SAME_HASH)
    b = make_rec("b.jpg", d, "exif", SAME_HASH_2, SAME_HASH_2, size_bytes=500)
    dropped = find_near_duplicate_clusters([a, b], phash_max_distance=8, dhash_max_distance=6)
    assert dropped == {b.source: a.source}


def test_phash_match_but_dhash_mismatch_is_not_clustered():
    d = datetime(2026, 1, 10, 9, 0, 0)
    a = make_rec("a.jpg", d, "exif", SAME_HASH, SAME_HASH)
    b = make_rec("b.jpg", d, "exif", SAME_HASH_2, DIFFERENT_HASH)
    dropped = find_near_duplicate_clusters([a, b], phash_max_distance=8, dhash_max_distance=6)
    assert dropped == {}


def test_reliable_dates_more_than_a_day_apart_are_never_compared():
    # Even with identical hashes, photos reliably dated >1 day apart are
    # pruned before comparison and so are never flagged as duplicates.
    a = make_rec("a.jpg", datetime(2026, 1, 10), "exif", SAME_HASH, SAME_HASH)
    b = make_rec("b.jpg", datetime(2026, 3, 1), "exif", SAME_HASH, SAME_HASH)
    dropped = find_near_duplicate_clusters([a, b], phash_max_distance=8, dhash_max_distance=6)
    assert dropped == {}


def test_mtime_dated_photo_matches_earlier_reliable_photo():
    # mtime (file landed on disk) is after the reliably-dated photo's capture
    # time -- a valid duplicate pair since mtime >= true capture date holds.
    reliable = make_rec("orig.jpg", datetime(2026, 1, 10, 9, 0, 0), "exif", SAME_HASH, SAME_HASH)
    mtime_dated = make_rec(
        "copy.jpg", datetime(2026, 1, 10, 20, 0, 0), "mtime", SAME_HASH_2, SAME_HASH_2, size_bytes=1
    )
    dropped = find_near_duplicate_clusters(
        [reliable, mtime_dated], phash_max_distance=8, dhash_max_distance=6
    )
    assert dropped == {mtime_dated.source: reliable.source}


def test_mtime_earlier_than_reliable_date_is_impossible_so_not_matched():
    # mtime can't predate the real capture date, so if an mtime-dated photo's
    # mtime is earlier than a reliably-dated photo's date, they can't be the
    # same file and must not be matched even if the hashes agree.
    reliable = make_rec("orig.jpg", datetime(2026, 1, 10, 20, 0, 0), "exif", SAME_HASH, SAME_HASH)
    mtime_dated = make_rec("copy.jpg", datetime(2026, 1, 10, 9, 0, 0), "mtime", SAME_HASH, SAME_HASH)
    dropped = find_near_duplicate_clusters(
        [reliable, mtime_dated], phash_max_distance=8, dhash_max_distance=6
    )
    assert dropped == {}


def test_undated_photo_is_always_compared_regardless_of_distance():
    reliable_near = make_rec("near.jpg", datetime(2026, 1, 10), "exif", DIFFERENT_HASH, DIFFERENT_HASH)
    reliable_far = make_rec("far.jpg", datetime(2026, 6, 1), "exif", SAME_HASH, SAME_HASH)
    undated = make_rec("undated.jpg", None, "none", SAME_HASH_2, SAME_HASH_2, size_bytes=1)
    dropped = find_near_duplicate_clusters(
        [reliable_near, reliable_far, undated], phash_max_distance=8, dhash_max_distance=6
    )
    # undated matches reliable_far (same hash), not reliable_near (different hash)
    assert dropped == {undated.source: reliable_far.source}


def test_cluster_members_must_directly_match_the_chosen_winner():
    # The greedy cluster is built against the anchor (first item seen), not
    # the eventual quality winner. If B and
    # C both match anchor A, but B and C don't match each other, and B (not
    # A) turns out to be the quality winner, C must NOT be quarantined as a
    # "duplicate of B" when it was never actually confirmed close to B.
    d = datetime(2026, 1, 10, 9, 0, 0)
    hash_a = imagehash.hex_to_hash("0000000000000000")
    hash_b = imagehash.hex_to_hash("0000000000000001")  # distance 1 from A
    hash_c = imagehash.hex_to_hash("0000000000000006")  # distance 2 from A, distance 3 from B
    dhash_same = imagehash.hex_to_hash("ffffffffffffffff")  # identical dhash for all three

    a = make_rec("a.jpg", d, "exif", hash_a, dhash_same, size_bytes=10)
    b = make_rec("b.jpg", d, "exif", hash_b, dhash_same, size_bytes=99999)  # highest quality -> winner
    c = make_rec("c.jpg", d, "exif", hash_c, dhash_same, size_bytes=50)

    dropped = find_near_duplicate_clusters([a, b, c], phash_max_distance=2, dhash_max_distance=2)

    assert dropped.get(a.source) == b.source  # a truly matches winner b (distance 1)
    assert c.source not in dropped  # c was only ever confirmed close to the anchor a, not to winner b


def test_winner_prefers_non_whatsapp_and_larger_resolution():
    d = datetime(2026, 1, 10, 9, 0, 0)
    whatsapp_copy = make_rec(
        "wa.jpg", d, "exif", SAME_HASH, SAME_HASH, is_whatsapp_any=True, width=100, height=100
    )
    original = make_rec("orig.jpg", d, "exif", SAME_HASH_2, SAME_HASH_2, width=4000, height=3000)
    dropped = find_near_duplicate_clusters(
        [whatsapp_copy, original], phash_max_distance=8, dhash_max_distance=6
    )
    assert dropped == {whatsapp_copy.source: original.source}
