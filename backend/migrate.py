"""Neon PostgreSQL + pgvector 用の冪等マイグレーション実行スクリプト。

使い方:
    # DATABASE_URL_UNPOOLED（優先・Direct 接続）または DATABASE_URL を設定して実行
    python -m backend.migrate
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

try:
    import psycopg
except ImportError:  # pragma: no cover - 通常は requirements.txt で導入済み
    psycopg = None  # type: ignore[assignment]

load_dotenv()

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


def get_migration_database_url() -> tuple[str, str]:
    """マイグレーション用の接続 URL と参照元環境変数名を返す。

    Neon のベストプラクティスに従い、DDL・拡張作成には Direct 接続
    （DATABASE_URL_UNPOOLED）を優先使用し、未指定時のみ DATABASE_URL へフォールバックする。
    """
    unpooled = os.getenv("DATABASE_URL_UNPOOLED", "").strip()
    if unpooled:
        return unpooled, "DATABASE_URL_UNPOOLED"

    pooled = os.getenv("DATABASE_URL", "").strip()
    if pooled:
        return pooled, "DATABASE_URL"

    raise RuntimeError(
        "マイグレーション用の接続 URL が設定されていません。"
        "DATABASE_URL_UNPOOLED（推奨）または DATABASE_URL を設定してください。"
    )


def list_migration_files(migrations_dir: Path = MIGRATIONS_DIR) -> list[Path]:
    """適用対象の SQL マイグレーションファイルをファイル名昇順で返す。"""
    if not migrations_dir.is_dir():
        return []
    return sorted(path for path in migrations_dir.glob("*.sql") if path.is_file())


def run_migrations(
    database_url: str | None = None,
    *,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> list[str]:
    """migrations/*.sql をファイル名順に冪等適用し、適用したファイル名一覧を返す。

    セキュリティ上、接続 URL や認証情報は一切ログ・標準出力へ出さない。
    """
    if psycopg is None:
        raise RuntimeError("psycopg がインストールされていません。`pip install psycopg[binary]` を実行してください。")

    if database_url is not None:
        target_url = database_url.strip()
        source_name = "explicit_argument"
        if not target_url:
            raise RuntimeError("マイグレーション用の接続 URL が空です。")
    else:
        target_url, source_name = get_migration_database_url()

    migration_files = list_migration_files(migrations_dir)
    if not migration_files:
        logger.warning("適用対象のマイグレーションファイルが見つかりませんでした: %s", migrations_dir)
        return []

    applied: list[str] = []
    # Neon（および万一 Pooled URL にフォールバックした場合）でも安全に実行できるよう
    # prepare_threshold=None を明示してサーバー側 prepared statement の衝突を防ぐ。
    with psycopg.connect(target_url, prepare_threshold=None) as conn:
        for sql_file in migration_files:
            sql_text = sql_file.read_text(encoding="utf-8").strip()
            if not sql_text:
                continue
            with conn.cursor() as cur:
                cur.execute(sql_text)
            conn.commit()
            applied.append(sql_file.name)
            logger.info("マイグレーションを適用しました (%s): %s", source_name, sql_file.name)

    return applied


def main() -> int:
    """CLI エントリポイント（python -m backend.migrate）。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        url, source_name = get_migration_database_url()
        applied = run_migrations(url)
    except Exception as exc:
        print(f"マイグレーションに失敗しました: {exc}", file=sys.stderr)
        return 1

    print(f"マイグレーション完了（接続元: {source_name} / 適用ファイル: {', '.join(applied)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
