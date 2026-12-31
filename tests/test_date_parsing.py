"""Tests for filename date-pattern parsing and resolve_date()'s
exif/filename/mtime fallback priority.
"""

from datetime import datetime

from organize_media import parse_date_from_filename, resolve_date


def test_iso_style_with_time():
    assert parse_date_from_filename("2018-04-26-09-01-34.jpg") == datetime(2018, 4, 26, 9, 1, 34)


def test_whatsapp_at_style():
    assert parse_date_from_filename("WhatsApp Image 2017-08-17 at 10.00.04.jpeg") == datetime(
        2017, 8, 17, 10, 0, 4
    )


def test_img_vid_style():
    assert parse_date_from_filename("IMG_20200103_112731.jpg") == datetime(2020, 1, 3, 11, 27, 31)
    assert parse_date_from_filename("VID_20200103_112731.mp4") == datetime(2020, 1, 3, 11, 27, 31)


def test_whatsapp_wa_pattern_date_only():
    dt = parse_date_from_filename("IMG-20200623-WA0049.jpg")
    assert dt == datetime(2020, 6, 23, 0, 0, 0)


def test_bare_date_only():
    assert parse_date_from_filename("2020-06-23.jpg") == datetime(2020, 6, 23, 0, 0, 0)


def test_epoch_milliseconds_filename():
    # 1796285354562 ms -> 2026-12-03 10:09:14.562 (local)
    dt = parse_date_from_filename("1796285354562.png")
    assert dt is not None
    assert dt.year == 2026 and dt.month == 12 and dt.day == 3


def test_epoch_seconds_filename():
    dt = parse_date_from_filename("1796285354.png")
    assert dt is not None
    assert dt.year == 2026


def test_no_date_in_filename_returns_none():
    assert parse_date_from_filename("random_photo_name.jpg") is None


def test_resolve_date_prefers_exif_over_filename(tmp_path):
    f = tmp_path / "IMG_20200103_112731.jpg"
    f.write_bytes(b"not a real image")
    exif_dates = [datetime(1999, 1, 1, 0, 0, 0)]
    dt, source, conflict = resolve_date(f, exif_dates)
    assert source == "exif"
    assert dt == datetime(1999, 1, 1, 0, 0, 0)
    assert conflict is not None  # EXIF (1999) disagrees with the filename (2020)


def test_resolve_date_falls_back_to_filename_when_no_exif(tmp_path):
    f = tmp_path / "IMG_20200103_112731.jpg"
    f.write_bytes(b"not a real image")
    dt, source, conflict = resolve_date(f, [])
    assert source == "filename"
    assert dt == datetime(2020, 1, 3, 11, 27, 31)
    assert conflict is None  # no EXIF to disagree with


def test_resolve_date_falls_back_to_mtime_when_nothing_else(tmp_path):
    f = tmp_path / "random_name.jpg"
    f.write_bytes(b"not a real image")
    dt, source, conflict = resolve_date(f, [])
    assert source == "mtime"
    assert dt is not None
    assert conflict is None


def test_resolve_date_rejects_insane_exif_year(tmp_path):
    f = tmp_path / "random_name.jpg"
    f.write_bytes(b"not a real image")
    # Year 1800 is outside the sane range (1990..now+1), should fall through to mtime.
    _dt, source, conflict = resolve_date(f, [datetime(1800, 1, 1)])
    assert source == "mtime"
    assert conflict is None


def test_resolve_date_no_conflict_when_dates_agree(tmp_path):
    f = tmp_path / "IMG_20200103_112731.jpg"
    f.write_bytes(b"not a real image")
    dt, source, conflict = resolve_date(f, [datetime(2020, 1, 3, 11, 27, 31)])
    assert source == "exif"
    assert dt == datetime(2020, 1, 3, 11, 27, 31)
    assert conflict is None


def test_resolve_date_conflict_only_compares_filename_date_precision(tmp_path):
    # "2020-06-23.jpg" carries no time-of-day, so a same-day EXIF timestamp
    # must not be reported as a conflict just because the clock times differ.
    f = tmp_path / "2020-06-23.jpg"
    f.write_bytes(b"not a real image")
    dt, source, conflict = resolve_date(f, [datetime(2020, 6, 23, 18, 45, 0)])
    assert source == "exif"
    assert conflict is None


def test_resolve_date_conflict_message_reports_both_dates(tmp_path):
    f = tmp_path / "IMG_20200103_112731.jpg"
    f.write_bytes(b"not a real image")
    dt, source, conflict = resolve_date(f, [datetime(2021, 3, 4, 5, 6, 7)])
    assert source == "exif"
    assert conflict is not None
    assert "2021-03-04" in conflict
    assert "2020-01-03" in conflict
