from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class DebriefPrompt:
    text: str


class DebriefStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    quiet_eye INTEGER NOT NULL CHECK (quiet_eye IN (0, 1))
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS convo_state (
                    user_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get_state(self, user_id: str) -> str | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT state FROM convo_state WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return str(row["state"]) if row else None

    def set_state(self, user_id: str, state: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO convo_state(user_id, state, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET state=excluded.state, updated_at=excluded.updated_at
                """,
                (user_id, state, now),
            )

    def clear_state(self, user_id: str) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM convo_state WHERE user_id = ?", (user_id,))

    def record_round(self, user_id: str, quiet_eye: bool) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT INTO rounds(user_id, date, quiet_eye) VALUES(?, ?, ?)",
                (user_id, date.today().isoformat(), 1 if quiet_eye else 0),
            )

    def rounds_count(self, user_id: str) -> int:
        with self._connect() as con:
            row = con.execute(
                "SELECT COUNT(*) AS n FROM rounds WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return int(row["n"]) if row else 0

    def quiet_eye_rate_last_n(self, user_id: str, n: int = 10) -> float:
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT quiet_eye
                FROM rounds
                WHERE user_id = ?
                ORDER BY date DESC, id DESC
                LIMIT ?
                """,
                (user_id, n),
            ).fetchall()

        if not rows:
            return 0.0

        total = len(rows)
        yes = sum(int(r["quiet_eye"]) for r in rows)
        return yes / total


class DebriefFlow:
    STATE_AWAIT_QUIET_EYE = "await_quiet_eye"

    @staticmethod
    def is_trigger(text: str) -> bool:
        t = (text or "").lower()
        return ("debrief" in t) or ("post round" in t) or ("post-round" in t)

    def start(self, store: DebriefStore, user_id: str) -> DebriefPrompt:
        store.set_state(user_id, self.STATE_AWAIT_QUIET_EYE)
        return DebriefPrompt(
            text="Did you complete your Quiet Eye routine on every shot? (yes/no)\n\n🏌️ – Ai Golf Brain"
        )

    def handle_message(self, store: DebriefStore, user_id: str, text: str) -> str | None:
        state = store.get_state(user_id)
        if state != self.STATE_AWAIT_QUIET_EYE:
            return None

        t = (text or "").strip().lower()
        if t in {"y", "yes", "yeah", "yep"}:
            quiet_eye = True
        elif t in {"n", "no", "nope"}:
            quiet_eye = False
        else:
            return "Quick one: yes or no — did you complete your Quiet Eye routine on every shot?\n\n🏌️ – Ai Golf Brain"

        store.record_round(user_id=user_id, quiet_eye=quiet_eye)
        store.clear_state(user_id)

        total = store.rounds_count(user_id)
        base = "Logged. Nice work staying intentional.\n\n🏌️ – Ai Golf Brain"

        if total >= 5:
            rate = store.quiet_eye_rate_last_n(user_id, n=10)
            pct = int(round(rate * 100))
            return (
                f"Logged.\n\nYour Quiet Eye routine rate: {pct}% over last 10 rounds. "
                "Keep it up! 🏌️\n\n🏌️ – Ai Golf Brain"
            )

        return base

