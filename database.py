"""SQLite persistence layer for AeroMind MRO (ATA 32 Life Limited Parts tracker)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "aeromind_mvp.db"

INITIAL_AIRCRAFT_STATUS: dict[str, Any] = {
    "aircraft_model": "Airbus A320-214",
    "registration": "HS-TXA",
    "total_fh": 24850.5,
    "total_fc": 14210,
}

INITIAL_ATA32_COMPONENTS: list[dict[str, Any]] = [
    {
        "part_number": "C20581000",
        "component_name": "Main Wheel Carbon Brake Assembly",
        "ata_chapter": "ATA 32-42",
        "current_fc": 1850,
        "limit_fc": 2000,
        "current_fh": 3100.0,
        "limit_fh": 4000.0,
    },
    {
        "part_number": "D23589000",
        "component_name": "MLG Shock Strut Seal Kit",
        "ata_chapter": "ATA 32-11",
        "current_fc": 4200,
        "limit_fc": 5000,
        "current_fh": 7600.0,
        "limit_fh": 9000.0,
    },
    {
        "part_number": "201532001",
        "component_name": "Anti-Skid Tachometer Transducer",
        "ata_chapter": "ATA 32-42",
        "current_fc": 3100,
        "limit_fc": 6000,
        "current_fh": 5200.0,
        "limit_fh": 10000.0,
    },
    {
        "part_number": "32-11-450",
        "component_name": "NLG Retraction Actuator",
        "ata_chapter": "ATA 32-31",
        "current_fc": 6800,
        "limit_fc": 7500,
        "current_fh": 11200.0,
        "limit_fh": 12000.0,
    },
    {
        "part_number": "32-40-112",
        "component_name": "Main Landing Gear Tire",
        "ata_chapter": "ATA 32-41",
        "current_fc": 210,
        "limit_fc": 300,
        "current_fh": 350.0,
        "limit_fh": 500.0,
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if needed and seed realistic Airbus A320 ATA 32 LLPs on first run."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llp_components (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                part_number TEXT UNIQUE NOT NULL,
                component_name TEXT NOT NULL,
                ata_chapter TEXT NOT NULL DEFAULT 'ATA 32',
                current_fc INTEGER NOT NULL,
                limit_fc INTEGER NOT NULL,
                current_fh REAL NOT NULL,
                limit_fh REAL NOT NULL,
                last_updated TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS flight_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                logged_at TEXT NOT NULL,
                added_fh REAL NOT NULL,
                added_fc INTEGER NOT NULL,
                notes TEXT NOT NULL DEFAULT ''
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS aircraft_status (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                aircraft_model TEXT NOT NULL,
                registration TEXT NOT NULL,
                total_fh REAL NOT NULL,
                total_fc INTEGER NOT NULL,
                last_updated TEXT NOT NULL
            )
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM llp_components").fetchone()[0]
        if count == 0:
            _seed_initial_components(conn)

        ac_count = conn.execute("SELECT COUNT(*) FROM aircraft_status").fetchone()[0]
        if ac_count == 0:
            _seed_aircraft_status(conn)
        conn.commit()


def _seed_aircraft_status(conn: sqlite3.Connection) -> None:
    now = _utc_now_iso()
    conn.execute(
        """
        INSERT OR REPLACE INTO aircraft_status (
            id, aircraft_model, registration, total_fh, total_fc, last_updated
        ) VALUES (1, ?, ?, ?, ?, ?)
        """,
        (
            INITIAL_AIRCRAFT_STATUS["aircraft_model"],
            INITIAL_AIRCRAFT_STATUS["registration"],
            float(INITIAL_AIRCRAFT_STATUS["total_fh"]),
            int(INITIAL_AIRCRAFT_STATUS["total_fc"]),
            now,
        ),
    )


def _seed_initial_components(conn: sqlite3.Connection) -> None:
    now = _utc_now_iso()
    conn.executemany(
        """
        INSERT INTO llp_components (
            part_number,
            component_name,
            ata_chapter,
            current_fc,
            limit_fc,
            current_fh,
            limit_fh,
            last_updated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                item["part_number"],
                item["component_name"],
                item["ata_chapter"],
                item["current_fc"],
                item["limit_fc"],
                item["current_fh"],
                item["limit_fh"],
                now,
            )
            for item in INITIAL_ATA32_COMPONENTS
        ],
    )


def classify_health(max_usage_pct: float) -> str:
    """Classify component health based on highest life usage percentage."""
    if max_usage_pct > 90.0:
        return "Critical"
    if max_usage_pct >= 75.0:
        return "Warning"
    return "Normal"


def get_all_components(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return all tracked LLP components with computed usage, RUL, and health status."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                part_number,
                component_name,
                ata_chapter,
                current_fc,
                limit_fc,
                current_fh,
                limit_fh,
                last_updated
            FROM llp_components
            ORDER BY id ASC
            """
        ).fetchall()

    components: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        fc_usage_pct = (item["current_fc"] / item["limit_fc"]) * 100.0 if item["limit_fc"] > 0 else 0.0
        fh_usage_pct = (item["current_fh"] / item["limit_fh"]) * 100.0 if item["limit_fh"] > 0 else 0.0
        max_usage_pct = max(fc_usage_pct, fh_usage_pct)
        rul_pct = max(0.0, 100.0 - max_usage_pct)
        limiting_factor = "FC" if fc_usage_pct >= fh_usage_pct else "FH"

        item.update(
            {
                "fc_usage_pct": round(fc_usage_pct, 1),
                "fh_usage_pct": round(fh_usage_pct, 1),
                "max_usage_pct": round(max_usage_pct, 1),
                "rul_pct": round(rul_pct, 1),
                "remaining_fc": max(0, int(item["limit_fc"] - item["current_fc"])),
                "remaining_fh": round(max(0.0, float(item["limit_fh"] - item["current_fh"])), 1),
                "limiting_factor": limiting_factor,
                "status": classify_health(max_usage_pct),
            }
        )
        components.append(item)

    return components


def get_aircraft_status(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return live Airbus A320-214 (HS-TXA) airframe Fleet Hours and Cycles from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT aircraft_model, registration, total_fh, total_fc, last_updated
            FROM aircraft_status
            WHERE id = 1
            """
        ).fetchone()
    if row is None:
        return dict(INITIAL_AIRCRAFT_STATUS, last_updated=_utc_now_iso())
    return dict(row)


def log_flight(
    added_fh: float,
    added_fc: int,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> None:
    """Increment FH and FC across the aircraft airframe and all active ATA 32 LLPs."""
    if added_fh < 0 or added_fc < 0:
        raise ValueError("Flight hours and flight cycles must be non-negative.")
    if added_fh == 0 and added_fc == 0:
        raise ValueError("Enter a positive value for flight hours or flight cycles.")

    init_db(db_path)
    now = _utc_now_iso()
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE aircraft_status
            SET
                total_fh = ROUND(total_fh + ?, 2),
                total_fc = total_fc + ?,
                last_updated = ?
            WHERE id = 1
            """,
            (float(added_fh), int(added_fc), now),
        )
        conn.execute(
            """
            UPDATE llp_components
            SET
                current_fh = ROUND(current_fh + ?, 2),
                current_fc = current_fc + ?,
                last_updated = ?
            """,
            (float(added_fh), int(added_fc), now),
        )
        conn.execute(
            """
            INSERT INTO flight_logs (logged_at, added_fh, added_fc, notes)
            VALUES (?, ?, ?, ?)
            """,
            (now, float(added_fh), int(added_fc), notes.strip()),
        )
        conn.commit()


def get_flight_logs(limit: int = 10, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Fetch most recent logged flights."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, logged_at, added_fh, added_fc, notes
            FROM flight_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def reset_demo_data(db_path: Path = DB_PATH) -> None:
    """Restore the SQLite database to the initial seeded aircraft status and 5 ATA 32 components."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM llp_components")
        conn.execute("DELETE FROM flight_logs")
        conn.execute("DELETE FROM aircraft_status")
        _seed_initial_components(conn)
        _seed_aircraft_status(conn)
        conn.commit()
