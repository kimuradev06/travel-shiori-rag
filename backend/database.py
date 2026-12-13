"""SQLite データベースの接続管理・初期化・CRUD 処理。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Iterator

DEFAULT_SQLITE_DB_PATH = "travel_shiori.db"

# 共有 ID の生成に使う乱数バイト数（16 バイト = 128 bit ≒ URL-safe 22 文字）
# 推測（ブルートフォース）による他人のしおり閲覧を防ぐため、十分なエントロピーを確保する
SHARE_ID_TOKEN_BYTES = 16

# 1つのしおりあたりに登録できる各データの件数上限（テスト時に patch.object で差し替え可能）
MAX_SCHEDULES_PER_TRIP = 100
MAX_PACKING_ITEMS_PER_TRIP = 100
MAX_NOTES_PER_TRIP = 100


class TripItemLimitError(ValueError):
    """1つのしおりあたりの登録件数上限を超えたときに送出する例外。"""


def generate_share_id() -> str:
    """推測されにくい URL-safe な共有 ID（128 bit・22 文字）を生成する。"""
    return secrets.token_urlsafe(SHARE_ID_TOKEN_BYTES)


def get_db_path() -> str:
    """環境変数 SQLITE_DB_PATH から SQLite ファイルのパスを取得する。"""
    return os.getenv("SQLITE_DB_PATH", "").strip() or DEFAULT_SQLITE_DB_PATH


def _now_iso() -> str:
    """現在の UTC 日時を ISO 8601 形式の文字列で返す。"""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """SQLite 接続を開き、処理終了後に自動でコミット・クローズする。"""
    db_path = get_db_path()
    parent_dir = Path(db_path).parent
    if str(parent_dir) not in ("", "."):
        parent_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """アプリ起動時に必要なテーブルを自動作成する。"""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                share_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS schedules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trip_id INTEGER NOT NULL,
                day_label TEXT NOT NULL DEFAULT '',
                start_time TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT '',
                memo TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS packing_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trip_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                is_checked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trip_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE
            );
            """
        )


def _row_to_packing_item(row: sqlite3.Row) -> dict:
    """packing_items の行を dict に変換し、is_checked を bool に揃える。"""
    item = dict(row)
    item["is_checked"] = bool(item["is_checked"])
    return item


# --- しおり (trips) ---


def create_trip(share_id: str, title: str, description: str = "") -> dict:
    """新しいしおりを作成して返す。"""
    created_at = _now_iso()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO trips (share_id, title, description, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (share_id, title, description, created_at),
        )
        row = conn.execute(
            "SELECT * FROM trips WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def get_trip_by_share_id(share_id: str) -> dict | None:
    """share_id でしおりを1件取得する。見つからなければ None。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM trips WHERE share_id = ?",
            (share_id,),
        ).fetchone()
        return dict(row) if row is not None else None


# --- 予定 (schedules) ---


def list_schedules(trip_id: int) -> list[dict]:
    """指定したしおりの予定一覧を取得する。"""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM schedules
            WHERE trip_id = ?
            ORDER BY day_label ASC, start_time ASC, id ASC
            """,
            (trip_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def count_schedules(trip_id: int) -> int:
    """指定したしおりの予定件数を返す。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM schedules WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


def create_schedule(
    trip_id: int,
    title: str,
    day_label: str = "",
    start_time: str = "",
    location: str = "",
    memo: str = "",
) -> dict:
    """予定を1件追加して返す。上限に達している場合は TripItemLimitError を送出する。"""
    created_at = _now_iso()
    with get_connection() as conn:
        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM schedules WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        if count_row is not None and int(count_row["cnt"]) >= MAX_SCHEDULES_PER_TRIP:
            raise TripItemLimitError(
                f"1つのしおりに登録できる予定は最大 {MAX_SCHEDULES_PER_TRIP} 件までです。"
            )
        cursor = conn.execute(
            """
            INSERT INTO schedules (trip_id, day_label, start_time, title, location, memo, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (trip_id, day_label, start_time, title, location, memo, created_at),
        )
        row = conn.execute(
            "SELECT * FROM schedules WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def delete_schedule(trip_id: int, schedule_id: int) -> bool:
    """指定したしおりに属する予定を削除する。削除できたら True。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM schedules WHERE id = ? AND trip_id = ?",
            (schedule_id, trip_id),
        )
        return cursor.rowcount > 0


# --- 持ち物 (packing_items) ---


def list_packing_items(trip_id: int) -> list[dict]:
    """指定したしおりの持ち物一覧を取得する。"""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM packing_items
            WHERE trip_id = ?
            ORDER BY id ASC
            """,
            (trip_id,),
        ).fetchall()
        return [_row_to_packing_item(row) for row in rows]


def count_packing_items(trip_id: int) -> int:
    """指定したしおりの持ち物件数を返す。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM packing_items WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


def create_packing_item(trip_id: int, name: str) -> dict:
    """持ち物を1件追加して返す。上限に達している場合は TripItemLimitError を送出する。"""
    created_at = _now_iso()
    with get_connection() as conn:
        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM packing_items WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        if count_row is not None and int(count_row["cnt"]) >= MAX_PACKING_ITEMS_PER_TRIP:
            raise TripItemLimitError(
                f"1つのしおりに登録できる持ち物は最大 {MAX_PACKING_ITEMS_PER_TRIP} 件までです。"
            )
        cursor = conn.execute(
            """
            INSERT INTO packing_items (trip_id, name, is_checked, created_at)
            VALUES (?, ?, 0, ?)
            """,
            (trip_id, name, created_at),
        )
        row = conn.execute(
            "SELECT * FROM packing_items WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return _row_to_packing_item(row)


def update_packing_item(trip_id: int, item_id: int, is_checked: bool) -> dict | None:
    """持ち物のチェック状態を更新して返す。対象がなければ None。"""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE packing_items
            SET is_checked = ?
            WHERE id = ? AND trip_id = ?
            """,
            (int(is_checked), item_id, trip_id),
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM packing_items WHERE id = ?",
            (item_id,),
        ).fetchone()
        return _row_to_packing_item(row)


def delete_packing_item(trip_id: int, item_id: int) -> bool:
    """指定したしおりに属する持ち物を削除する。削除できたら True。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM packing_items WHERE id = ? AND trip_id = ?",
            (item_id, trip_id),
        )
        return cursor.rowcount > 0


# --- 自由メモ (notes) ---


def list_notes(trip_id: int) -> list[dict]:
    """指定したしおりの自由メモ一覧を取得する。"""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM notes
            WHERE trip_id = ?
            ORDER BY id ASC
            """,
            (trip_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def count_notes(trip_id: int) -> int:
    """指定したしおりの自由メモ件数を返す。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notes WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


def create_note(trip_id: int, content: str) -> dict:
    """自由メモを SQLite に保存して返す。上限に達している場合は TripItemLimitError を送出する。"""
    created_at = _now_iso()
    with get_connection() as conn:
        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notes WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        if count_row is not None and int(count_row["cnt"]) >= MAX_NOTES_PER_TRIP:
            raise TripItemLimitError(
                f"1つのしおりに登録できる自由メモは最大 {MAX_NOTES_PER_TRIP} 件までです。"
            )
        cursor = conn.execute(
            """
            INSERT INTO notes (trip_id, content, created_at)
            VALUES (?, ?, ?)
            """,
            (trip_id, content, created_at),
        )
        row = conn.execute(
            "SELECT * FROM notes WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def delete_note(trip_id: int, note_id: int) -> bool:
    """指定したしおりに属する自由メモを SQLite から削除する。削除できたら True。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM notes WHERE id = ? AND trip_id = ?",
            (note_id, trip_id),
        )
        return cursor.rowcount > 0
