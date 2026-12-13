-- 旅行のしおり＋RAGアプリ：Neon PostgreSQL + pgvector 初期スキーマ（冪等）
-- 構造化データ（trips / schedules / packing_items）と
-- 自由メモ＋384次元埋め込みベクトル（notes.embedding）を単一の PostgreSQL に統合する。

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS trips (
    id SERIAL PRIMARY KEY,
    share_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS schedules (
    id SERIAL PRIMARY KEY,
    trip_id INTEGER NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    day_label TEXT NOT NULL DEFAULT '',
    start_time TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    memo TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS packing_items (
    id SERIAL PRIMARY KEY,
    trip_id INTEGER NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    is_checked BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS notes (
    id SERIAL PRIMARY KEY,
    trip_id INTEGER NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- インデックス（share_id 検索および trip_id 単位での絞り込み・削除を高速化）
-- ※ 1しおりあたり最大100件のメモを trip_id で厳密に絞り込むため、
--    trip_id の B-Tree インデックス＋正確なコサイン距離計算（<=>）で高速かつ再現率100%を維持できる。
CREATE INDEX IF NOT EXISTS idx_trips_share_id ON trips (share_id);
CREATE INDEX IF NOT EXISTS idx_schedules_trip_id ON schedules (trip_id);
CREATE INDEX IF NOT EXISTS idx_packing_items_trip_id ON packing_items (trip_id);
CREATE INDEX IF NOT EXISTS idx_notes_trip_id ON notes (trip_id);
