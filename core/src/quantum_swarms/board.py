"""SQLite event history with append-only triggers and a verifiable hash chain."""

import hashlib
import json
import sqlite3
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Board:
    def __init__(self, path: Path | str):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, round INTEGER NOT NULL, actor TEXT NOT NULL,
                type TEXT NOT NULL, window INTEGER, payload TEXT NOT NULL,
                parents TEXT NOT NULL, previous_hash TEXT NOT NULL, hash TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
        """)

    def append(self, round, actor, kind, payload, window=None, parents=()):
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            prior = self.connection.execute(
                "SELECT id, hash FROM events ORDER BY id DESC LIMIT 1"
            ).fetchone()
            identifier, previous = (prior["id"] + 1, prior["hash"]) if prior else (1, "0" * 64)
            if any(
                isinstance(p, bool) or not isinstance(p, int) or not 0 < p < identifier
                for p in parents
            ):
                raise ValueError("Parents must refer to existing earlier events")
            event = dict(
                id=identifier,
                round=round,
                actor=actor,
                type=kind,
                window=window,
                payload=payload,
                parents=list(parents),
                previous_hash=previous,
            )
            digest = hashlib.sha256(canonical(event).encode()).hexdigest()
            self.connection.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    round,
                    actor,
                    kind,
                    window,
                    canonical(payload),
                    canonical(list(parents)),
                    previous,
                    digest,
                ),
            )
            self.connection.commit()
            return identifier
        except Exception:
            self.connection.rollback()
            raise

    def events(self, actor=None):
        query = "SELECT * FROM events" + (" WHERE actor=?" if actor else "") + " ORDER BY id"
        rows = self.connection.execute(query, (actor,) if actor else ())
        return [
            dict(row, payload=json.loads(row["payload"]), parents=json.loads(row["parents"]))
            for row in rows
        ]

    def verify(self):
        previous = "0" * 64
        for i, event in enumerate(self.events(), 1):
            digest = event.pop("hash")
            if event["id"] != i or event["previous_hash"] != previous:
                raise ValueError("Broken event sequence")
            if hashlib.sha256(canonical(event).encode()).hexdigest() != digest:
                raise ValueError("Event hash mismatch")
            if any(not 0 < parent < i for parent in event["parents"]):
                raise ValueError("Invalid event ancestry")
            previous = digest
        return True

    def export(self, path: Path):
        self.verify()
        path.write_text("".join(canonical(e) + "\n" for e in self.events()))

    def close(self):
        self.connection.close()
