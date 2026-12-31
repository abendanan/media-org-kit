# media-org-kit

Photo/Video Album Organizer

A small personal toolkit to clean up and organize a messy phone/WhatsApp photo
archive into a dated family album, with duplicate detection, blur review,
and face-based people clustering — tuned for "good enough for the family
album," not professional photo curation.

Runs under WSL/Ubuntu (reads/writes Windows paths via `/mnt/c/...`,
`/mnt/d/...`). Everything runs locally — no network calls, no third-party
service, nothing leaves your machine, which matters given the face
clustering step.

See [`docs/architecture.md`](docs/architecture.md) for diagrams of how the
two scripts and their output fit together.

## Scripts

- **`init_env.sh`** — one-time setup: installs build tools for `dlib` (plus
  `ffmpeg`/`exiftool`, reserved for a possible future feature, see
  [Known limitations](#safety-guarantees-and-known-limitations)), creates a
  Python venv at `~/venvs/photo-organizer`, and installs every Python
  dependency both scripts need (see [Requirements](#requirements) for a
  minimal/core-only install).
- **`organize_media.py`** — scans a source photo/video folder, deduplicates
  (including against everything already organized in a previous run),
  flags blur, sorts everything into dated folders.
- **`build_people_index.py`** — runs after `organize_media.py`; detects
  faces in the organized photos, clusters them by person, and lets you
  assign real names to clusters.
- **`config.py`** / **`organizer_config.example.toml`** — optional shared
  tuning/policy file for both scripts (see [Configuration](#configuration)).

Both main scripts default to a **dry run** (nothing is moved/written except
`pipeline_audit.csv` and logs) — pass `--apply` to actually write changes.
`--source-dir`/`--output-dir` (and `--organized-dir`) are required; there
are no built-in default paths.

## Requirements

- **Python 3.11+** (the toolkit uses the standard-library `tomllib` module,
  added in 3.11).
- **Platforms**:
  - *Tested*: Ubuntu under WSL2 on Windows, reading/writing Windows paths
    via `/mnt/c/...`.
  - *Likely to work, not regularly tested*: native Ubuntu/Debian Linux.
  - *Untested*: native macOS and native Windows. The main risk is
    `face_recognition`'s `dlib` dependency, which compiles from source and
    doesn't always have prebuilt wheels available on every platform/Python
    version combination — `organize_media.py` itself has no OS-specific code.
- **Dependencies** are split so you only install what you need:
  - [`requirements-core.txt`](requirements-core.txt) — required to run
    `organize_media.py` (Pillow, `pillow-heif`, OpenCV, `imagehash`, NumPy).
  - [`requirements-faces.txt`](requirements-faces.txt) — additionally
    required for `build_people_index.py`'s face clustering
    (`face_recognition`/`dlib`, scikit-learn).
  - [`requirements-dev.txt`](requirements-dev.txt) — needed only to run the
    test suite (see [Tests](#tests)); not needed to run the scripts.
  - `init_env.sh` installs core + faces (everything) into a dedicated venv;
    run `pip install -r requirements-core.txt` by hand instead if you only
    want to organize photos/videos without face clustering.
- All direct dependencies use permissive licenses (MIT, BSD, Apache-2.0, or
  the Boost Software License) with no GPL/copyleft terms, compatible with
  this project's own [MIT license](LICENSE). The `face_recognition` model
  weights (`dlib`'s ResNet face-recognition model) are released into the
  public domain by their author.

## Typical workflow

```bash
# One-time setup
./init_env.sh
source ~/venvs/photo-organizer/bin/activate

# 1. Dry run: see what would happen, without touching anything
# (repeat --source-dir for more than one folder, e.g. a phone export and a
# separate WhatsApp backup; photos and videos are both detected by extension
# regardless of which --source-dir they're under)
python organize_media.py --source-dir /path/to/source/photos --output-dir /path/to/organized

# 2. Inspect pipeline_audit.csv, adjust via --config if needed (see
#    organizer_config.example.toml), then actually run it
python organize_media.py --source-dir /path/to/source/photos --output-dir /path/to/organized --apply

# 3. Face clustering
python build_people_index.py --organized-dir /path/to/organized --apply

# 4. Open cluster_samples.csv, edit people_names.json to map
#    "cluster_000" -> "Juliette", etc., then re-run --apply to relabel
#    by_person/ without re-encoding every photo (face_cache.pkl is reused)
python build_people_index.py --organized-dir /path/to/organized --apply
```

To assign or change people's names, edit only `people_names.json` and rerun
`build_people_index.py --apply` with the same organized directory. Existing
face encodings are reused, making subsequent runs much faster. Do not
manually edit the cache, centroids, or manifest files.

Adding more photos later? Just re-run step 1/2 with `--source-dir` pointing
at the new batch and the same `--output-dir` — see
[Re-running / adding new photos](#re-running--adding-new-photos-later).

## What `organize_media.py` does

- **Scans** the source folder recursively, skipping WhatsApp `Sent`/`Private`
  folders, cache/thumbnail folders, and ignored filenames.
- **Resolves a date** for each photo in priority order: EXIF
  `DateTimeOriginal`/`DateTimeDigitized`/`DateTime` → date parsed from the
  filename (WhatsApp patterns, `IMG_YYYYMMDD_HHMMSS`, ISO dates, or bare
  Unix epoch seconds/milliseconds) → file mtime as a last resort. Each
  photo's `date_source` (`exif`/`filename`/`mtime`/`none`) is recorded.
- **Deduplicates**: exact byte-identical files via SHA-256 are skipped
  outright (`skip_already_in_archive`/`skip_exact_duplicate`) and never
  moved anywhere, since there's nothing new to file. Near-duplicates (e.g. a
  WhatsApp-recompressed resend, or a burst of near-identical shots) are
  detected via a combined pHash + dHash check — both must agree, which
  avoids false positives on visually-similar-but-different content (e.g. two
  different screenshots sharing the same app template) — but this is
  **review-only, not auto-quarantine**: both photos stay on the normal
  `YYYY-MM/` timeline — this includes a near-duplicate that looks
  higher-quality than an already-archived copy, which is sorted in
  normally too (with a note suggesting it, not the archived copy, as the
  likely preferred one) rather than quarantined for manual promotion; the
  archived copy is still never auto-replaced. The finding (which other
  photo it resembles, a similarity distance, capture time, and an advisory
  "likely preferred copy" — never auto-applied) is recorded in
  `pipeline_audit.csv`'s `detail` column, separately from the `sort_ym`
  routing action itself, and shown as a side-by-side pair (both photos,
  paths, capture times, dimensions, sizes, sharpness) in the
  `near_duplicates` contact sheet (see `--contact-sheets`). Nothing is
  auto-classified as a "WhatsApp duplicate" based on similarity, file size,
  or sharpness alone — you decide what (if anything) to remove.
  Both the exact and near-duplicate checks also run against a persisted
  `dedup_index.json` of everything already organized in previous runs, so
  re-importing overlapping or re-exported source material is still
  recognized consistently across runs (see
  [Re-running / adding new photos](#re-running--adding-new-photos-later)).
  Only a copy actually sitting on the `YYYY-MM/` timeline counts as the
  canonical "already archived" copy for the exact-match check — a
  quarantined/review copy of the same bytes never suppresses a genuine
  reimport. The index self-heals: if it's missing or corrupt, it's rebuilt
  automatically by rescanning `--output-dir`; `--rebuild-index` forces that
  on demand. Every entry is also re-verified against the real file on disk
  on each run (not just "does something still exist at that path") — an
  entry is dropped and treated as not-yet-archived if its file was deleted,
  overwritten with different bytes, or can't be read, so a stale/edited
  archive copy can never wrongly vouch for a reimport.
- **Flags blur** via Laplacian variance (tuned by default for "visibly
  blurry," not pixel-perfect sharpness) and saves a face-aware sharpened
  alternative if it meaningfully improves. Face masking during this step is
  best-effort (Haar can miss a profile/tilted face and leave it unmasked),
  not a guarantee — it never changes the original file either way, only an
  optional derivative copy in `_blur_review/`.
- **Date discrepancies**: EXIF-first date priority is unchanged, but when a
  valid EXIF date and a date independently parsed from the filename
  disagree — compared only at whatever precision the filename pattern
  actually carries (a date-only filename is never assumed to carry a
  time-of-day or timezone) — both dates and which one was used are recorded
  as a `date_conflict` note in the audit. The date is never silently
  "corrected" or timezone-adjusted; EXIF still wins, this only surfaces the
  disagreement for you to check.
- Supports **HEIC/HEIF** (the default iPhone photo format) via `pillow-heif`.
- A single unreadable/corrupt file is skipped (logged as `skip_unreadable`)
  instead of aborting the whole scan. A photo whose bytes are readable but
  can't actually be decoded as a valid image — including a file truncated
  partway through, which can still report plausible-looking dimensions from
  its header alone — is also skipped (`skip_undecodable`) rather than being
  sorted as if it were a normal photo.
- **Routes** each unique photo to:
  - its `YYYY-MM/` folder (the common case — including a near-duplicate of
    another kept photo; see above), or
  - `_quarantine/screenshots/` if the filename/folder matches a screenshot
    pattern (WhatsApp-origin photos are **not** quarantined just for being
    from WhatsApp), or
  - `_quarantine/whatsapp/` if `quarantine_policy = "always"` is configured
    (every WhatsApp-origin photo).
- **Renames** every file to `YYYYMMDD_HHMMSS.ext` by default (the original
  filename is dropped); a numeric `_1`, `_2` suffix is added only on a
  genuine collision (two different photos resolving to the same
  timestamp). The folder/filename format is configurable (see
  [Configuration](#configuration)).
- Refuses to run if any `--source-dir` is the same as, or nested inside,
  `--output-dir` (or vice versa), or if two `--source-dir` folders overlap
  each other — scanning the output tree as input would otherwise treat
  already-organized files as new and progressively rename/reshuffle the
  whole archive, and scanning the same files twice under two sources would
  double-count them.
- Writes `pipeline_audit.csv` (every file, its action, resolved date,
  blur status, and why) even during a dry run, flushed row-by-row during
  `--apply` so a killed/crashed run still leaves an accurate record of
  everything moved so far.
- With `--apply` and `--detect-faces` (off by default — see
  [What `--detect-faces` does and doesn't do](#what---detect-faces-does-and-doesnt-do)),
  also writes `people_index_todo.csv`, a rough starter list of photos with an
  approximate Haar face count. Both it and the `faces` contact sheet are
  approximate aids, not a reliable filter for people-indexing —
  `build_people_index.py`'s own independent, more accurate dlib-based
  detection (see below) is unaffected either way and scans every eligible
  photo regardless of this flag.
- **Crash safety**: every move is durably recorded to an append-only
  `dedup_index.journal.jsonl` *before* the move is attempted (not just
  batched into the full `dedup_index.json` every 50 moves), and synced to
  disk immediately. If `--apply` is killed or crashes mid-run, the next run
  consolidates the journal back into the index automatically — nothing
  already moved gets silently reimported as a duplicate, and nothing is
  lost. A dry run never writes to the journal, the index, or any other
  state file; it only computes and reports what *would* happen.

### What `--detect-faces` does and doesn't do

`organize_media.py` uses a lightweight Haar cascade (OpenCV) for two
unrelated purposes, which this flag separates:

- **Face-aware sharpen masking** — stays on by default (unless
  `--skip-faces`). When a blurry photo's sharpened `_blur_review/` copy is
  generated, detected face boxes are excluded from the sharpening mask so
  faces aren't over-sharpened. This is best-effort, not a guarantee (a
  missed profile/tilted face gets no mask), but it only ever affects that
  optional derivative copy — the original file is untouched either way.
- **Face counting / `faces` review sheet / `people_index_todo.csv`** — off
  by default, opt in with `--detect-faces`. A pilot comparison against
  hand-counted photos found Haar correct on only 7/26 (dlib, used
  independently by `build_people_index.py`, got 17/26 on the same photos),
  including false positives (e.g. a photo of birds counted as having faces)
  and misses on profile/group shots — accurate enough as a rough triage aid,
  not as a reliable count. When enabled, counts are labeled estimates in the
  audit and sheets; `rec.face_count` (and the CSV's `faces=` detail) is
  `not checked`, not `0`, for any photo this wasn't run on — don't read a
  missing count as "zero faces found". The same detection pass already run
  for a photo that also needs sharpen-masking is reused instead of detecting
  twice. A run without `--detect-faces` leaves any existing
  `people_index_todo.csv` from a previous `--detect-faces` run untouched
  instead of overwriting it with an empty one (the `faces` sheet is
  similarly left alone, since an empty bucket is never written).

`--skip-faces` disables Haar entirely — no counting even with
`--detect-faces`, and no face-aware masking either; sharpening (if the photo
is blurry and improves enough) still runs on the full image unmasked.

## What `build_people_index.py` does

- Scans the organized `YYYY-MM` photos (skipping `by_person/`,
  `_quarantine/`, `_duplicates_whatsapp/`, `_blur_review/`), detects faces
  and 128-d encodings (`face_recognition`), caching results per photo so
  repeat runs only process new/changed files.
- Clusters faces by similarity (DBSCAN); cluster IDs are kept stable
  across runs by matching new cluster centroids against the previous
  run's, so a `people_names.json` mapping doesn't silently break when new
  photos are added. **A cluster is a suggestion to verify, not a certain
  identification**: a pilot run on ~140 photos found 23 cases where more
  than one face detected in the same photo (sometimes four distinct faces)
  was assigned to the same cluster. Always skim `cluster_samples.csv` and
  the `_face_review/` sheets before trusting a cluster's assigned name.
- Creates **hard links** by default (not symlinks — see note below) inside
  `by_person/<Name-or-cluster_id>/`, so you can browse photos by person
  without duplicating storage.
- Generates a representative **face-review sheet** per cluster in
  `_face_review/<cluster_id>.jpg` — a handful of face crops picked by
  proximity to the cluster's centroid (most typical first) and bounding-box
  size (a cheap stand-in for a clear, close-up face), from distinct source
  photos, captioned with the cluster ID/assigned name/photo count — so you
  can tell clusters apart and decide on names without opening
  `cluster_samples.csv` and browsing full photos one by one. Unclustered
  (singleton/ambiguous) faces get their own `unclustered.jpg` sheet,
  captioned per-photo rather than implying they're the same person. A
  missing/unreadable source photo is skipped in favor of the next
  candidate. Sheets are regenerated every `--apply` run and a sheet for a
  cluster that's since been renamed/merged/removed is deleted automatically.
- Tracks exactly which `by_person/` links it created/verified last run in
  `by_person_manifest.json`, so a rename/merge of a cluster can clean up the
  old links on the next run. That cleanup is deliberately conservative: a
  link is only ever removed when it's verifiably still this tool's own
  (never a path outside this archive's own `by_person/` folder, and never a
  file a user has since replaced), and only when removing it can't destroy
  the last surviving copy of a photo (e.g. if the original on the timeline
  was itself deleted). When in doubt, it leaves the file in place and logs a
  warning instead of guessing. `by_person/` links created manually, or by a
  version of this tool older than the manifest, aren't tracked by it and are
  never touched by this cleanup.

## Generated output files, explained

Inside the folder passed as `--output-dir` / `--organized-dir`:

| Path | Written by | What it is |
|---|---|---|
| `YYYY-MM/` | organize_media.py | Your actual organized photos/videos, renamed to `YYYYMMDD_HHMMSS.ext` — including near-duplicates, which are review-only and never moved elsewhere (see `pipeline_audit.csv` and the `near_duplicates` contact sheet for the finding) |
| `_duplicates_whatsapp/` | organize_media.py | Legacy only: a bucket a version of this tool before near-duplicate review-only existed may have written. No longer created by a current run |
| `_blur_review/` | organize_media.py | Sharpened alternative copies for photos flagged as blurry (original still lives in `YYYY-MM/`) |
| `_quarantine/screenshots/` | organize_media.py | Screenshots, set aside from the main timeline |
| `_quarantine/whatsapp/` | organize_media.py | Only with `quarantine_policy = "always"`: every WhatsApp-origin photo |
| `_quarantine/better_than_archived/` | organize_media.py | Legacy only: a bucket a version of this tool before near-duplicate review-only existed may have written. No longer created by a current run — see `YYYY-MM/` above |
| `pipeline_audit.csv` | organize_media.py | One row per scanned file for the **most recent run only**: source path, destination path, action taken, resolved date/date_source, blur status/score, resolution, and a human-readable reason. A near-duplicate/better-than-archived finding's counterpart is referenced by its own final path so both photos in a pair are locatable after `--apply` |
| `_audit_history/pipeline_audit_<timestamp>.csv` | organize_media.py | The previous run's `pipeline_audit.csv`, archived (by its own last-modified time) before being overwritten, so run history isn't lost |
| `dedup_index.json` | organize_media.py | sha256/pHash/dHash + destination for every file ever organized, so later runs recognize already-archived photos. Safe to delete — it's rebuilt automatically from `--output-dir`'s contents |
| `dedup_index.journal.jsonl` | organize_media.py | Append-only crash-safety journal; one durably-synced line per move, written before the full index is next flushed. Consolidated into `dedup_index.json` and deleted again on the next run — safe to delete by hand too |
| `people_index_todo.csv` | organize_media.py | Only written/overwritten with `--detect-faces`: a rough starter list of photos with an approximate Haar face count — not a reliable filter, see [What `--detect-faces` does and doesn't do](#what---detect-faces-does-and-doesnt-do). A run without `--detect-faces` leaves an existing one from a previous run untouched |
| `face_cache.pkl` | build_people_index.py | Cached face boxes + 128-d encodings per photo, keyed by path/size/mtime, so re-runs only re-encode new/changed photos. Loaded with `pickle` — a trust boundary, see [Known limitations](#safety-guarantees-and-known-limitations) |
| `cluster_centroids.json` | build_people_index.py | Mean encoding per cluster, used to keep cluster IDs stable across runs |
| `people_names.json` | build_people_index.py | Your mapping of `cluster_NNN` → real name; edit this file, then re-run `--apply` |
| `cluster_samples.csv` | build_people_index.py | One row per cluster: assigned name (if any), photo count, and a few sample photo paths — use this to decide names |
| `people_index.csv` | build_people_index.py | One row per detected face: person/cluster, photo path, link path, link status, face bounding box |
| `by_person/<Name>/` | build_people_index.py | One folder per person, containing hard links to their photos in `YYYY-MM/` |
| `by_person_manifest.json` | build_people_index.py | Tracks exactly which `by_person/` links this tool created/verified last run, so later cleanup only ever considers removing links it recognizes as its own (see note above) |
| `_face_review/<cluster_id>.jpg`, `_face_review/unclustered.jpg` | build_people_index.py | Representative face crops per cluster, for identifying/naming clusters without browsing full photos (see above). Fully regenerated each run; safe to delete |
| `_face_review_manifest.json` | build_people_index.py | Records generated sheet filenames and SHA-256 content digests. Cleanup and replacement only touch matching regular files; unowned, changed, or legacy sheets without a recorded digest are preserved. |

**Note on corrupt state files:** if `people_names.json` or
`cluster_centroids.json` is ever found unparseable (hand-edited mistake,
interrupted write, etc.), it's backed up to `<name>.corrupt-<timestamp>`
before being reset, so naming work already done isn't silently lost — not
applicable during a dry run, which never writes anything to disk.

**Note on `by_person/` links:** these are real NTFS **hard links**, not
symlinks. A symlink created from WSL on a `/mnt/c` or `/mnt/d` path is a
WSL-only reparse point — Windows Explorer, Photos, and PowerShell don't
recognize it (shows as an empty, broken 0-byte file). Hard links are
indistinguishable from the original file to any Windows app, so
`by_person/` folders open and browse normally.

## Configuration

Both scripts work with zero configuration. To override tuning/policy, copy
[`organizer_config.example.toml`](organizer_config.example.toml), edit what
you want to change, and pass it with `--config your_config.toml`:

- **Dedup sensitivity**: pHash/dHash max distance.
- **Blur**: the "blurry" threshold and minimum sharpening gain to keep.
- **Naming**: the `YYYY-MM` folder format and `YYYYMMDD_HHMMSS` filename
  format ([strftime patterns](#naming-formats)), or keep original filenames.
- **WhatsApp policy**: quarantine only actual duplicates (default), or
  every WhatsApp-origin photo.
- **Face clustering**: DBSCAN `eps`/`min_samples`, cluster-match distance,
  and hardlink-vs-symlink preference for `by_person/`.

An unknown section or key in the file raises an error immediately rather
than being silently ignored. See [`CHANGELOG.md`](CHANGELOG.md) for the
history of released behavior changes.

### Naming formats

`folder_format` and `filename_format` are Python
[`strftime` patterns](https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes)
applied to each photo's resolved date, e.g.:

| Pattern | Example output |
|---|---|
| `%Y-%m` (default folder) | `2026-03` |
| `%Y-%m-%d` | `2026-03-18` |
| `%Y/%m` | **rejected** — see below |
| `%Y%m%d_%H%M%S` (default filename) | `20260318_143000` |
| `%Y-%m-%d_%H-%M-%S` | `2026-03-18_14-30-00` |

Both patterns must render to a **single path component**: a pattern
containing (or that expands to, like the locale-dependent `%D` on Linux) a
`/` or `\`, or that renders to `.` or `..`, is rejected at config-load time
rather than silently escaping `--output-dir`. If you want nested
`YYYY/MM`-style folders, note that this is intentionally not supported —
only a single configurable folder level is.

Set `preserve_original_filename = true` under `[naming]` instead of
renaming by date — the photo keeps its original filename (still sorted
into `folder_format`, still protected from collisions by a numeric
suffix). `filename_format` is unused when this is enabled.

## Re-running / adding new photos later

`organize_media.py` **moves** files out of every `--source-dir`, so the
normal pattern is: drop newly-transferred photos into a folder, run the
script with `--output-dir` pointing at your existing archive, and repeat
whenever you have more. Already-organized photos are never in that folder
anymore, so nothing gets reprocessed.

If your transfer method sometimes re-exports photos you've already
archived (e.g. a backup tool that re-syncs your whole phone library, not
just what's new), that's also safe: every run checks new photos against
`dedup_index.json` (everything already in `--output-dir`), not just against
each other, so an already-archived photo is recognized and skipped instead
of filed a second time.

The one thing to never do: point a `--source-dir` at (or inside) your
`--output-dir`. The script refuses to run if you try (see above).

Renaming or relocating the whole `--output-dir` (e.g. moving the archive to
a new drive) is also safe: `dedup_index.json` records each file's location
relative to the archive root, not as an absolute path, so the index is
still valid at the new location on the next run.

### Moving a quarantined photo back onto the timeline

Neither script has a built-in "un-quarantine" command, but the move is
simple since a quarantined file already has the standard
`YYYYMMDD_HHMMSS.ext` name:

1. Move the file from `_quarantine/<category>/` to the `YYYY-MM/` folder
   matching its own filename's date (creating the folder if needed).
2. Run `organize_media.py --apply --rebuild-index` once against that same
   `--output-dir`. `--rebuild-index` rebuilds `dedup_index.json` from
   scratch by scanning the archive's actual current contents — needed
   because the index still remembers the old quarantine path until you do
   this, since the move happened outside the script.

## Safety guarantees and known limitations

**Guarantees:**
- Neither script ever deletes a source file. `organize_media.py` *moves*
  files out of every `--source-dir`; `build_people_index.py` only
  creates/removes its own hard links under `by_person/`, never the
  originals.
- A dry run (the default — no `--apply`) never moves a file, never links,
  and never writes any persisted state (index, cache, manifests, centroids,
  names map). It does still write purely informational/preview output: a
  log file, `pipeline_audit.csv` (archiving the previous run's copy into
  `_audit_history/` first, same as `--apply`), and, if you pass
  `--contact-sheets`, the JPEG thumbnail grids in `_review_sheets/`.
- Both scripts refuse to write through a pre-existing symlink at any
  output path, and refuse paths that would resolve outside the archive
  root — including via a naming format, a replaced directory, or a
  manually-edited state file.
- A single unreadable/corrupt/truncated file is skipped and logged, never
  aborts the whole run.

**Known limitations, intentionally out of scope for this release:**
- **Move, not copy**: `organize_media.py` always moves source files; there
  is no copy mode yet. Make sure your source folder is something you're
  fine seeing emptied out (or itself a copy) before running `--apply`.
- **No video date metadata (EXIF/ffprobe)**: unlike photos, videos don't
  get date metadata extracted — the date falls back to filename pattern or
  file mtime. `ffmpeg`/`exiftool` are installed by `init_env.sh` in
  anticipation of this but aren't used by either script yet.
- **Scanned photos with no EXIF and no dated filename fall back to file
  mtime**: a digitized old photo (e.g. `Scan0012.jpg` from a flatbed
  scanner) typically has no EXIF date, so if its filename doesn't carry a
  recognizable date either, it's filed under the scan/transfer date, not
  the photo's real date. Check `date_source=mtime` rows in
  `pipeline_audit.csv` after a dry run to catch these, and either rename
  the file with a recognizable date before running, or move the organized
  copy to the right `YYYY-MM/` folder afterward (see
  [Re-running / adding new photos](#re-running--adding-new-photos-later)
  for why `--rebuild-index` is needed after a manual move).
- **No configurable exclude patterns**: skipped folder/filename patterns
  (WhatsApp `Sent`/`Private`, thumbnail caches, etc.) are built-in, not
  user-configurable.
- **CSV-only audit output**: no JSON/structured export yet.
- **`face_cache.pkl` is a trust boundary, not a validated format**: it's
  loaded with Python's `pickle`, which can execute arbitrary code for a
  maliciously crafted file. This is safe under normal use because the file
  lives inside your own `--organized-dir`, but it is not sandboxed or
  verified — don't run either script against an archive whose contents you
  don't trust (e.g. restored from an unknown source, or on a shared
  machine). A corrupted (but not maliciously crafted) cache file is handled
  gracefully as a cache miss, not a security guarantee.
- **No built-in migration helper**: moving an organized archive (with its
  `by_person/` hard links) to a new machine or drive is left to you and
  your regular file-copy/backup tooling. Whatever you use, be aware that a
  tool which doesn't explicitly preserve hard links will turn each
  `by_person/` link into an independent file copy instead of shared
  storage with the original in `YYYY-MM/` — this doesn't lose or corrupt
  any data, but does use more disk space and decouples the copies.

## Trying it on synthetic data first

Before pointing either script at any real photos, you can sanity-check the
install with a few throwaway images:

```bash
python -c "
from PIL import Image
import pathlib
src = pathlib.Path('/tmp/sample_photos')
src.mkdir(parents=True, exist_ok=True)
for i in range(5):
    Image.new('RGB', (640, 480), color=(i * 40, 100, 200)).save(src / f'IMG_{i:04d}.jpg')
"
python organize_media.py --source-dir /tmp/sample_photos --output-dir /tmp/sample_organized
```

This dry-runs the full pipeline against disposable data so you can confirm
the environment is set up correctly before running against a real,
backed-up photo library — see
[Re-running / adding new photos](#re-running--adding-new-photos-later) for
the recommended first real run.

## Tests

```bash
pip install -r requirements-dev.txt  # or: init_env.sh already includes pytest
pytest
```

170+ fast unit/integration tests cover date parsing/resolution (including
EXIF-vs-filename conflict detection), destination-collision handling, the
near-duplicate date-pruning logic and review-only routing (within a single
import and across successive imports), the opt-in `--detect-faces` flag,
`config.py`, the dedup index (including crash-journal recovery and
reconciliation against disk), the `--source-dir`/`--output-dir` overlap
guard (including overlap between multiple `--source-dir` folders), and
`build_people_index.py`'s link/manifest safety, cluster-ID
bookkeeping, and face-review-sheet generation (with the real face detector
always monkeypatched out, so no test needs `dlib`/`face_recognition`
installed) — no real images, WSL, or GPU required. CI runs the same full
suite on every push.

### Contributing

This is a small personal-use toolkit, kept deliberately lightweight (no
GUI, database, or cloud sync planned). Pull requests are welcome for bug
fixes and small, focused improvements in that spirit:

1. Install test dependencies: `pip install -r requirements-dev.txt`.
2. Run `pytest` and make sure it's still green.
3. Keep changes scoped — add a regression test for any bug fix, and avoid
   unrelated refactoring/reformatting in the same change.

## License

[MIT](LICENSE)
