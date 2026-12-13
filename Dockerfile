# ==============================================================================
# Stage 1: フロントエンド（React + Vite）のビルド
# ------------------------------------------------------------------------------
# Node.js イメージでフロントエンドを静的ファイル（dist/）にビルドします。
# 最終イメージには Node.js を含めないため、イメージサイズを軽く保てます。
# ==============================================================================
FROM node:22-slim AS frontend-builder

WORKDIR /frontend

# 依存関係の定義ファイルだけを先にコピーして、ビルドキャッシュを効かせる
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# フロントエンドのソースコードをコピーして本番用ビルド（dist/）を生成
COPY frontend/ ./
RUN npm run build


# ==============================================================================
# Stage 2: バックエンド（FastAPI）＋ビルド済みフロントエンドの実行環境
# ------------------------------------------------------------------------------
# Python イメージに FastAPI とビルド済みの frontend/dist をまとめ、
# 1つのコンテナで画面配信と API の両方を提供します。
# ==============================================================================
FROM python:3.13-slim

# Python の出力をバッファせずログに即時表示し、.pyc 生成を抑える設定
# データ保存先と待ち受けポートのデフォルト値も定義する
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SQLITE_DB_PATH=/app/data/shiori.db \
    CHROMA_DB_PATH=/app/data/chroma_db \
    PORT=8000

WORKDIR /app

# Python の依存ライブラリをインストール（requirements.txt を先にコピーしてキャッシュ活用）
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# バックエンド本体、PostgreSQL マイグレーション SQL、Stage 1 でビルドしたフロントエンド成果物をコピー
COPY backend/ ./backend/
COPY migrations/ ./migrations/
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# 非 root ユーザーを作成し、データ保存先ディレクトリ（/app/data）の権限を整える
# ※ ChromaDB の埋め込みモデルキャッシュ用にホームディレクトリも作成する
RUN useradd --create-home --uid 10001 --shell /bin/sh appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app /app/data \
    && chmod 775 /app/data

USER appuser

# コンテナが公開するデフォルトポート
EXPOSE 8000

# クラウド環境（Render / Cloud Run / Fly.io 等）から渡される PORT に対応して起動
# exec を使うことで uvicorn が停止シグナル（SIGTERM）を直接受け取れるようにする
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
