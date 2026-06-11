"""
SQLite-backed photo store for WoundAI.

We use SQLite (Python stdlib, file-based, zero-config, open-source) to
persist user-captured wound photos so they survive server restart. The
patient/wound metadata still comes from `patients_data.PATIENTS` for v2 — only
the photo blobs go to disk.

Schema:
    photos(
      id          TEXT PRIMARY KEY,
      wound_id    TEXT NOT NULL,
      taken_at    TEXT NOT NULL,
      image_b64   BLOB NOT NULL,
      meta_json   TEXT,
      created_at  TEXT NOT NULL
    )

PHIPA note:
    The DB lives at <repo>/data/woundai.db, on the same machine as the API
    server. No data is written to a remote service. The image bytes are
    base64-encoded; in production this is replaced with Epic's DocumentReference
    upload to keep all PHI inside the EHR.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock

_DB_PATH = Path(__file__).parent.parent / "data" / "woundai.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_LOCK = Lock()


def _conn():
    c = sqlite3.connect(_DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _LOCK, _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS photos (
              id          TEXT PRIMARY KEY,
              wound_id    TEXT NOT NULL,
              taken_at    TEXT NOT NULL,
              image_b64   BLOB NOT NULL,
              meta_json   TEXT,
              created_at  TEXT NOT NULL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_photos_wound ON photos(wound_id, taken_at DESC)")


def save_photo(wound_id, image_b64, meta=None, taken_at=None):
    """Persist a photo. Returns the saved row as a dict."""
    photo_id = f"P-{wound_id}-{int(datetime.utcnow().timestamp() * 1000)}"
    taken_at = taken_at or datetime.utcnow().date().isoformat()
    created  = datetime.utcnow().isoformat()
    meta_json = json.dumps(meta or {})
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO photos (id, wound_id, taken_at, image_b64, meta_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (photo_id, wound_id, taken_at, image_b64, meta_json, created),
        )
    return {
        "id": photo_id, "wound_id": wound_id, "date": taken_at,
        "image_b64": image_b64, "meta": meta or {},
    }


def list_photos(wound_id):
    """Return all photos for a wound, newest first."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT id, wound_id, taken_at AS date, image_b64, meta_json, created_at "
            "FROM photos WHERE wound_id = ? ORDER BY taken_at DESC, created_at DESC",
            (wound_id,),
        ).fetchall()
    out = []
    for r in rows:
        out.append({
            "id":        r["id"],
            "date":      r["date"],
            "image_b64": r["image_b64"] if isinstance(r["image_b64"], str) else r["image_b64"].decode("ascii"),
            "meta":      json.loads(r["meta_json"] or "{}"),
        })
    return out


def count_photos(wound_id):
    with _LOCK, _conn() as c:
        return c.execute("SELECT COUNT(*) AS n FROM photos WHERE wound_id = ?", (wound_id,)).fetchone()["n"]


# Initialise on import
init()
