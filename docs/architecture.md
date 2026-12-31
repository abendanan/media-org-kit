# Architecture

Diagrams for how the toolkit's two scripts fit together, what each one does
internally, and how the archive behaves across repeated imports over time.
These render directly on GitHub (Mermaid); no extra tooling needed.

## 1. Big picture

```mermaid
flowchart LR
    subgraph Source material
        P[Phone / WhatsApp / screenshots folder]
    end

    P --> OM[organize_media.py]

    OM --> YM["YYYY-MM/ (sorted photos & videos,\nincluding near-duplicates and\nbetter-than-archived copies --\nreview-only, flagged in the audit,\nnever auto-moved)"]
    OM --> QD["_quarantine/ (screenshots,\nWhatsApp policy)"]
    OM --> BR["_blur_review/ (flagged + sharpened copies)"]
    OM --> AUD[pipeline_audit.csv]
    OM -.->|"previous run's CSV,\narchived before being overwritten"| AH[_audit_history/]
    OM --> DI[dedup_index.json]
    OM -.->|"written before each move,\nconsolidated + cleared next run"| DJ[dedup_index.journal.jsonl]

    YM --> BPI[build_people_index.py]
    BPI --> BP["by_person/&lt;Name&gt;/ (hard links)"]
    BPI --> FR["_face_review/&lt;cluster_id&gt;.jpg\n(representative face crops)"]
    BPI --> PI[people_index.csv]
    BPI --> NM[people_names.json]
    BPI -.->|"tracks which links are\nthis tool's own, for safe cleanup"| MF[by_person_manifest.json]
```

## 2. `organize_media.py` internal pipeline

```mermaid
flowchart TD
    A[Scan one or more --source-dir folders] --> A1{"Fully decodable\nimage?"}
    A1 -- no --> A2[skip_undecodable]
    A1 -- yes --> B["Hash, EXIF/GPS, blur score,\n+ approximate face count\nonly if --detect-faces"]
    B --> C{"SHA-256 matches a\nCANONICAL dedup_index.json\nentry (on the timeline)?"}
    C -- yes --> C1[skip_already_in_archive]
    C -- no --> D{"SHA-256 seen\nearlier in this run?"}
    D -- yes --> D1[skip_exact_duplicate]
    D -- no --> E["Near-duplicate check\n(pHash + dHash, date-pruned,\nonly against canonical entries) --\nreview-only: never changes routing"]
    E --> F{Routing decision}
    F -- "screenshot" --> H[_quarantine/screenshots/]
    F -- "WhatsApp + policy=always" --> I[_quarantine/whatsapp/]
    F -- "otherwise (incl. a near-dup of\nsomething else, or looking HIGHER\nquality than an archived copy)" --> J["YYYY-MM/ (sort_ym) -- the only\naction marked canonical. A\nnear-dup/better-than-archived\nfinding + advisory preferred copy\ngoes in the audit's detail column\nonly; an archived copy is never\nauto-replaced"]
    J --> K{"blur_score <\nthreshold?"}
    K -- yes --> L["_blur_review/\n(+ face-aware sharpened copy if it\nactually helps -- masking is\nbest-effort, not a guarantee)"]
    K -- no --> M[kept as-is]
    J --> N[pipeline_audit.csv row]
    H --> N
    I --> N
    J -.->|"journaled BEFORE the move,\nthen moved"| O["dedup_index.journal.jsonl\n(consolidated into dedup_index.json\nand flushed periodically/at the end)"]
```

## 3. `build_people_index.py` internal pipeline

```mermaid
flowchart TD
    A["Scan organized_dir\n(skip by_person/, _quarantine/, etc.)"] --> B{"Cached in\nface_cache.pkl\nwith same size+mtime?"}
    B -- yes --> C[Reuse cached face boxes/encodings]
    B -- no --> D["face_recognition: detect + encode faces\n(then cache, flushed every N photos)"]
    C --> E[Collect all face encodings]
    D --> E
    E --> F["DBSCAN clustering\n(eps / min_samples from config)"]
    F --> G["Match new cluster centroids against\ncluster_centroids.json (previous run)"]
    G --> H["Stable cluster_NNN IDs\n(reused where matched, new otherwise)"]
    H --> I["Look up people_names.json\n(cluster_NNN -> real name, if set)"]
    I --> J["ensure_link(): create/verify link\n(refuses to overwrite a file\nit doesn't already own)"]
    J --> J1["by_person/&lt;Name or cluster_NNN&gt;/\n(hard link per face's photo)"]
    J --> J2["by_person_manifest.json\n(record of links this run owns)"]
    I --> K[people_index.csv]
    I --> L[cluster_samples.csv]
    H --> M["Rank faces per cluster by centroid\ndistance + bbox size, crop, render sheet"]
    M --> N["_face_review/&lt;cluster_id&gt;.jpg\n(stale sheets deleted if their\ncluster no longer exists)"]
    J2 -.->|"next run: remove only links\nthis tool owns, never outside\nby_person/, never if it might be\nthe last surviving copy"| J
```

## 4. Life of the archive across repeated imports

Shows why re-running is safe even when source material overlaps a previous
import (e.g. a backup tool re-exports your whole phone library, not just the
new photos).

```mermaid
sequenceDiagram
    participant You
    participant OM as organize_media.py
    participant DJ as dedup_index.journal.jsonl
    participant DI as dedup_index.json
    participant Out as organized/

    You->>OM: --source-dir batch_1 --output-dir organized --apply
    OM->>DI: load (missing -> empty)
    loop each photo to move
        OM->>DJ: append + fsync entry (BEFORE the move)
        OM->>Out: move the file
    end
    OM->>DI: flush all entries, delete journal

    Note over You,Out: run is killed mid-way through batch_1 (simulating a crash)

    You->>OM: re-run the same command
    OM->>DI: load existing entries
    OM->>DJ: read any entries left from the killed run
    OM->>DI: merge + verify against disk (content hash, not just path),<br/>consolidate, delete journal
    OM->>Out: already-moved files are recognized, not duplicated

    Note over You,Out: weeks later, re-export includes old + new photos

    You->>OM: --source-dir batch_2 (overlaps batch_1) --output-dir organized --apply
    OM->>DI: load existing entries
    OM->>OM: hash every photo in batch_2
    OM->>DI: sha256/phash match a CANONICAL (on-timeline) entry? -> skip_already_in_archive
    OM->>Out: only genuinely new photos get moved
    OM->>DI: journal + flush entries for the new ones
```
