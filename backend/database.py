"""データベース接続管理・初期化・CRUD 処理（Neon PostgreSQL + pgvector / ローカル SQLite 両対応）。

環境変数 DATABASE_URL が設定されている場合は Neon PostgreSQL（Pooled 接続）＋ pgvector を使用し、
未設定時はローカル・オフラインテスト用の SQLite モードへ自動的にフォールバックする。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Iterator

from dotenv import load_dotenv

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - 通常は requirements.txt で導入済み
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_SQLITE_DB_PATH = "travel_shiori.db"
EMBEDDING_DIMENSION = 384

# 共有 ID の生成に使う乱数バイト数（16 バイト = 128 bit ≒ URL-safe 22 文字）
# 推測（ブルートフォース）による他人のしおり閲覧を防ぐため、十分なエントロピーを確保する
SHARE_ID_TOKEN_BYTES = 16

# 1つのしおりあたりに登録できる各データの件数上限（テスト時に patch.object で差し替え可能）
MAX_SCHEDULES_PER_TRIP = 100
MAX_PACKING_ITEMS_PER_TRIP = 100
MAX_NOTES_PER_TRIP = 100

_REQUIRED_PG_TABLES: tuple[str, ...] = ("trips", "schedules", "packing_items", "notes")


class TripItemLimitError(ValueError):
    """1つのしおりあたりの登録件数上限を超えたときに送出する例外。"""


def generate_share_id() -> str:
    """推測されにくい URL-safe な共有 ID（128 bit・22 文字）を生成する。"""
    return secrets.token_urlsafe(SHARE_ID_TOKEN_BYTES)


def get_database_url() -> str:
    """アプリ実行時用の PostgreSQL 接続 URL（Pooled 推奨）を返す。"""
    return os.getenv("DATABASE_URL", "").strip()


def get_unpooled_database_url() -> str:
    """マイグレーション用の Direct 接続 URL（未指定時は DATABASE_URL へフォールバック）を返す。"""
    return os.getenv("DATABASE_URL_UNPOOLED", "").strip() or get_database_url()


def is_postgres_enabled() -> bool:
    """DATABASE_URL が設定されており PostgreSQL + pgvector モードで動作するかを返す。"""
    return bool(get_database_url())


def get_db_path() -> str:
    """環境変数 SQLITE_DB_PATH から SQLite ファイルのパスを取得する。"""
    return os.getenv("SQLITE_DB_PATH", "").strip() or DEFAULT_SQLITE_DB_PATH


def _now_iso() -> str:
    """現在の UTC 日時を ISO 8601 形式の文字列で返す。"""
    return datetime.now(timezone.utc).isoformat()


def _validate_embedding(embedding: Sequence[float]) -> list[float]:
    """埋め込みベクトルが有限値かつ空でないことを検証し float リストへ変換する。"""
    values: list[float] = []
    for raw in embedding:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("埋め込みベクトルに有限でない値（NaN / Inf）が含まれています。")
        values.append(val)
    if not values:
        raise ValueError("埋め込みベクトルが空です。")
    return values


def format_vector_literal(embedding: Sequence[float]) -> str:
    """数値ベクトルを pgvector 用の文字列表現 '[0.1,0.2,...]' に整形する。"""
    values = _validate_embedding(embedding)
    return "[" + ",".join(repr(val) for val in values) + "]"


def _serialize_embedding_json(embedding: Sequence[float]) -> str:
    """SQLite の embedding TEXT カラム用に埋め込みベクトルを JSON 文字列化する。"""
    return json.dumps(_validate_embedding(embedding), separators=(",", ":"))


def _deserialize_embedding_json(raw: Any) -> list[float] | None:
    """SQLite の embedding TEXT カラムから数値ベクトルを復元する（未設定・破損時は None）。"""
    if raw is None or raw == "":
        return None
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    result: list[float] = []
    for item in parsed:
        try:
            val = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        result.append(val)
    return result


def _serialize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """SQLite / PostgreSQL の行を API スキーマ互換の dict へ統一変換する。"""
    item = dict(row)
    created_at = item.get("created_at")
    if isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        item["created_at"] = created_at.astimezone(timezone.utc).isoformat()
    if "is_checked" in item:
        item["is_checked"] = bool(item["is_checked"])
    item.pop("embedding", None)
    return item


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


@contextmanager
def get_pg_connection(database_url: str | None = None) -> Iterator[Any]:
    """Neon PostgreSQL 接続を開き、処理終了後に自動でコミット・クローズする。

    Neon の PgBouncer（トランザクションプール）環境での
    `prepared statement already exists` エラーを防ぐため、
    必ず `prepare_threshold=None` を指定する。
    """
    if psycopg is None:
        raise RuntimeError(
            "psycopg がインストールされていません。`pip install psycopg[binary]` を実行してください。"
        )
    url = (database_url if database_url is not None else get_database_url()).strip()
    if not url:
        raise RuntimeError("DATABASE_URL が設定されていません。")

    conn = psycopg.connect(url, row_factory=dict_row, prepare_threshold=None)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _postgres_schema_ready() -> bool:
    """PostgreSQL 側に必要な全テーブルが既に作成済みかを軽量クエリで確認する。"""
    with get_pg_connection() as conn:
        row = conn.execute(
            """
            SELECT
                to_regclass('public.trips') AS trips,
                to_regclass('public.schedules') AS schedules,
                to_regclass('public.packing_items') AS packing_items,
                to_regclass('public.notes') AS notes
            """
        ).fetchone()
    if row is None:
        return False
    return all(row.get(table_name) is not None for table_name in _REQUIRED_PG_TABLES)


def init_db() -> None:
    """アプリ起動時にデータベーススキーマを初期化する。

    - PostgreSQL モード: 既に全テーブルが存在していれば高速スキップし、
      未作成時のみ Direct 接続（DATABASE_URL_UNPOOLED、未指定時は DATABASE_URL）で
      マイグレーション SQL を適用する（Lambda コールドスタート負荷を最小化）。
    - SQLite モード: 従来どおりローカル SQLite にテーブルを自動作成する。
    """
    if is_postgres_enabled():
        if _postgres_schema_ready():
            logger.debug("PostgreSQL スキーマは既に適用済みのため初期化をスキップします。")
            return
        from backend import migrate

        logger.info("PostgreSQL テーブルが未作成のため初期マイグレーションを実行します。")
        migrate.run_migrations(get_unpooled_database_url())
        return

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
                embedding TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE
            );
            """
        )
        # 既存 SQLite ファイルとの後方互換: embedding カラムが無ければ安全に追加する
        existing_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(notes)").fetchall()
        }
        if "embedding" not in existing_cols:
            conn.execute("ALTER TABLE notes ADD COLUMN embedding TEXT;")


def _row_to_packing_item(row: Mapping[str, Any]) -> dict[str, Any]:
    """packing_items の行を dict に変換し、is_checked を bool に揃える。"""
    return _serialize_row(row)


# --- しおり (trips) ---


def create_trip(share_id: str, title: str, description: str = "") -> dict[str, Any]:
    """新しいしおりを作成して返す。"""
    created_at = _now_iso()
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                """
                INSERT INTO trips (share_id, title, description, created_at)
                VALUES (%s, %s, %s, %s)
                RETURNING id, share_id, title, description, created_at
                """,
                (share_id, title, description, created_at),
            ).fetchone()
            return _serialize_row(row)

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
        return _serialize_row(row)


def get_trip_by_share_id(share_id: str) -> dict[str, Any] | None:
    """share_id でしおりを1件取得する。見つからなければ None。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                """
                SELECT id, share_id, title, description, created_at
                FROM trips
                WHERE share_id = %s
                """,
                (share_id,),
            ).fetchone()
            return _serialize_row(row) if row is not None else None

    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM trips WHERE share_id = ?",
            (share_id,),
        ).fetchone()
        return _serialize_row(row) if row is not None else None


# --- 予定 (schedules) ---


def list_schedules(trip_id: int) -> list[dict[str, Any]]:
    """指定したしおりの予定一覧を取得する。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, trip_id, day_label, start_time, title, location, memo, created_at
                FROM schedules
                WHERE trip_id = %s
                ORDER BY day_label ASC, start_time ASC, id ASC
                """,
                (trip_id,),
            ).fetchall()
            return [_serialize_row(row) for row in rows]

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM schedules
            WHERE trip_id = ?
            ORDER BY day_label ASC, start_time ASC, id ASC
            """,
            (trip_id,),
        ).fetchall()
        return [_serialize_row(row) for row in rows]


def count_schedules(trip_id: int) -> int:
    """指定したしおりの予定件数を返す。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM schedules WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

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
) -> dict[str, Any]:
    """予定を1件追加して返す。上限に達している場合は TripItemLimitError を送出する。"""
    created_at = _now_iso()
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM schedules WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            if count_row is not None and int(count_row["cnt"]) >= MAX_SCHEDULES_PER_TRIP:
                raise TripItemLimitError(
                    f"1つのしおりに登録できる予定は最大 {MAX_SCHEDULES_PER_TRIP} 件までです。"
                )
            row = conn.execute(
                """
                INSERT INTO schedules (trip_id, day_label, start_time, title, location, memo, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id, trip_id, day_label, start_time, title, location, memo, created_at
                """,
                (trip_id, day_label, start_time, title, location, memo, created_at),
            ).fetchone()
            return _serialize_row(row)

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
        return _serialize_row(row)


def delete_schedule(trip_id: int, schedule_id: int) -> bool:
    """指定したしおりに属する予定を削除する。削除できたら True。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM schedules WHERE id = %s AND trip_id = %s",
                (schedule_id, trip_id),
            )
            return cursor.rowcount > 0

    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM schedules WHERE id = ? AND trip_id = ?",
            (schedule_id, trip_id),
        )
        return cursor.rowcount > 0


# --- 持ち物 (packing_items) ---


def list_packing_items(trip_id: int) -> list[dict[str, Any]]:
    """指定したしおりの持ち物一覧を取得する。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, trip_id, name, is_checked, created_at
                FROM packing_items
                WHERE trip_id = %s
                ORDER BY id ASC
                """,
                (trip_id,),
            ).fetchall()
            return [_row_to_packing_item(row) for row in rows]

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
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM packing_items WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM packing_items WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


def create_packing_item(trip_id: int, name: str) -> dict[str, Any]:
    """持ち物を1件追加して返す。上限に達している場合は TripItemLimitError を送出する。"""
    created_at = _now_iso()
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM packing_items WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            if count_row is not None and int(count_row["cnt"]) >= MAX_PACKING_ITEMS_PER_TRIP:
                raise TripItemLimitError(
                    f"1つのしおりに登録できる持ち物は最大 {MAX_PACKING_ITEMS_PER_TRIP} 件までです。"
                )
            row = conn.execute(
                """
                INSERT INTO packing_items (trip_id, name, is_checked, created_at)
                VALUES (%s, %s, FALSE, %s)
                RETURNING id, trip_id, name, is_checked, created_at
                """,
                (trip_id, name, created_at),
            ).fetchone()
            return _row_to_packing_item(row)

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


def update_packing_item(trip_id: int, item_id: int, is_checked: bool) -> dict[str, Any] | None:
    """持ち物のチェック状態を更新して返す。対象がなければ None。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                """
                UPDATE packing_items
                SET is_checked = %s
                WHERE id = %s AND trip_id = %s
                RETURNING id, trip_id, name, is_checked, created_at
                """,
                (bool(is_checked), item_id, trip_id),
            ).fetchone()
            return _row_to_packing_item(row) if row is not None else None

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
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM packing_items WHERE id = %s AND trip_id = %s",
                (item_id, trip_id),
            )
            return cursor.rowcount > 0

    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM packing_items WHERE id = ? AND trip_id = ?",
            (item_id, trip_id),
        )
        return cursor.rowcount > 0


# --- 自由メモ (notes) ---


def list_notes(trip_id: int) -> list[dict[str, Any]]:
    """指定したしおりの自由メモ一覧を取得する。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, trip_id, content, created_at
                FROM notes
                WHERE trip_id = %s
                ORDER BY id ASC
                """,
                (trip_id,),
            ).fetchall()
            return [_serialize_row(row) for row in rows]

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM notes
            WHERE trip_id = ?
            ORDER BY id ASC
            """,
            (trip_id,),
        ).fetchall()
        return [_serialize_row(row) for row in rows]


def count_notes(trip_id: int) -> int:
    """指定したしおりの自由メモ件数を返す。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM notes WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notes WHERE trip_id = ?",
            (trip_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


def create_note(
    trip_id: int,
    content: str,
    embedding: Sequence[float] | None = None,
) -> dict[str, Any]:
    """自由メモを保存して返す。上限に達している場合は TripItemLimitError を送出する。

    PostgreSQL（pgvector `vector(384)`）・SQLite（任意 JSON `TEXT`）のどちらでも
    本文と埋め込みベクトル（任意・未設定時は NULL）を単一 INSERT で原子的に保存する。
    """
    created_at = _now_iso()
    if is_postgres_enabled():
        vector_literal = format_vector_literal(embedding) if embedding is not None else None
        with get_pg_connection() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM notes WHERE trip_id = %s",
                (trip_id,),
            ).fetchone()
            if count_row is not None and int(count_row["cnt"]) >= MAX_NOTES_PER_TRIP:
                raise TripItemLimitError(
                    f"1つのしおりに登録できる自由メモは最大 {MAX_NOTES_PER_TRIP} 件までです。"
                )
            row = conn.execute(
                """
                INSERT INTO notes (trip_id, content, embedding, created_at)
                VALUES (%s, %s, %s::vector, %s)
                RETURNING id, trip_id, content, created_at
                """,
                (trip_id, content, vector_literal, created_at),
            ).fetchone()
            return _serialize_row(row)

    embedding_json = _serialize_embedding_json(embedding) if embedding is not None else None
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
            INSERT INTO notes (trip_id, content, embedding, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (trip_id, content, embedding_json, created_at),
        )
        row = conn.execute(
            "SELECT * FROM notes WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return _serialize_row(row)


def list_notes_with_embeddings(trip_id: int) -> list[dict[str, Any]]:
    """SQLite モードで指定した trip_id の自由メモと任意の埋め込みベクトルを取得する。"""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id AS note_id, content, embedding
            FROM notes
            WHERE trip_id = ?
            ORDER BY id ASC
            """,
            (trip_id,),
        ).fetchall()
    return [
        {
            "note_id": int(row["note_id"]),
            "content": str(row["content"]),
            "embedding": _deserialize_embedding_json(row["embedding"]),
        }
        for row in rows
    ]


def delete_note(trip_id: int, note_id: int) -> bool:
    """指定したしおりに属する自由メモを削除する（本文と埋め込みベクトルを同時削除）。"""
    if is_postgres_enabled():
        with get_pg_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM notes WHERE id = %s AND trip_id = %s",
                (note_id, trip_id),
            )
            return cursor.rowcount > 0

    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM notes WHERE id = ? AND trip_id = ?",
            (note_id, trip_id),
        )
        return cursor.rowcount > 0


def search_notes_by_vector(
    trip_id: int,
    query_embedding: Sequence[float],
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """PostgreSQL + pgvector で指定した trip_id のメモをコサイン距離（<=>）昇順で取得する。

    `AND embedding IS NOT NULL` を明示することで、API キー未設定時に保存された
    NULL ベクトル行が混在していてもエラーなく安全に検索できる。
    """
    vector_literal = format_vector_literal(query_embedding)
    base_sql = """
        SELECT
            id AS note_id,
            content,
            (embedding <=> %s::vector) AS distance
        FROM notes
        WHERE trip_id = %s
          AND embedding IS NOT NULL
        ORDER BY
            (embedding <=> %s::vector) ASC,
            id ASC
    """
    with get_pg_connection() as conn:
        if limit is not None:
            rows = conn.execute(
                base_sql + " LIMIT %s",
                (vector_literal, trip_id, vector_literal, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                base_sql,
                (vector_literal, trip_id, vector_literal),
            ).fetchall()

    return [
        {
            "note_id": int(row["note_id"]),
            "content": str(row["content"]),
            "distance": float(row["distance"]) if row["distance"] is not None else None,
        }
        for row in rows
    ]
