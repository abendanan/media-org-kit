"""Tests for EXIF date extraction, including the Exif sub-IFD (not just the
root IFD0), and date-source priority in resolve_date().
"""

from datetime import datetime

from PIL import ExifTags, Image

from organize_media import extract_exif_metadata, resolve_date


def _make_photo_with_exif_dates(path, root_datetime=None, original_datetime=None):
    exif = Image.Exif()
    if root_datetime is not None:
        exif[306] = root_datetime  # DateTime, lives directly in the root IFD0
    if original_datetime is not None:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[36867] = original_datetime  # DateTimeOriginal, lives in the Exif sub-IFD
        exif[ExifTags.IFD.Exif] = exif_ifd
    Image.new("RGB", (8, 8)).save(path, format="JPEG", exif=exif)


def test_extract_exif_metadata_reads_date_time_original_from_sub_ifd(tmp_path):
    # A typical camera/phone JPEG stores DateTimeOriginal in the Exif
    # sub-IFD, not the root IFD0. Only reading the root IFD means this (the
    # actual capture date) is silently missed.
    path = tmp_path / "photo.jpg"
    _make_photo_with_exif_dates(path, original_datetime="2021:03:04 05:06:07")
    dates, _gps, _w, _h = extract_exif_metadata(path)
    assert datetime(2021, 3, 4, 5, 6, 7) in dates


def test_resolve_date_prefers_exif_even_when_later_than_filename(tmp_path):
    # Date priority must be EXIF-first, not "earliest date wins" -- a later
    # EXIF date must still beat an earlier filename-parsed date.
    f = tmp_path / "IMG_20200103_112731.jpg"
    f.write_bytes(b"not a real image")
    exif_dates = [datetime(2021, 3, 4, 5, 6, 7)]
    dt, source, conflict = resolve_date(f, exif_dates)
    assert source == "exif"
    assert dt == datetime(2021, 3, 4, 5, 6, 7)
    # The filename (2020-01-03) disagrees with the selected EXIF date -- the
    # conflict must be surfaced, not silently dropped, even though EXIF still
    # correctly wins priority.
    assert conflict is not None
