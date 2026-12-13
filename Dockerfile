# ==============================================================================
# Stage 1: フロントエンド（React + TypeScript / Vite）のビルド
# ------------------------------------------------------------------------------
# Node.js イメージでフロントエンドを静的ファイル（dist/）へビルドします。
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
# Stage 2: ローカル Docker & AWS Lambda 共通ランタイム（単一 Dockerfile）
# ------------------------------------------------------------------------------
# - ローカル（docker compose up --build）でも AWS Lambda（arm64 / read-only /
#   非 root 任意 UID）でも、この 1 つの Dockerfile のまま動作します。
# - AWS Lambda Web Adapter（約 3 MB）は Lambda 環境でのみ自動起動し、
#   ローカル Docker 実行時は無視されるため無害です。
# - ChromaDB・ONNX 埋め込みモデルを廃止し、Python 依存は最小 5 パッケージのみ。
# ==============================================================================
FROM python:3.13-slim

# AWS Lambda Web Adapter を Lambda 拡張ディレクトリ（/opt/extensions）へ配置
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

# ローカル Docker / AWS Lambda 共通の環境変数
# - PORT / AWS_LWA_PORT: FastAPI と Lambda Web Adapter の待ち受けポートを 8000 に統一
# - AWS_LWA_READINESS_CHECK_PATH: FastAPI 起動完了を確認するヘルスチェックパス
# - HOME / SQLITE_DB_PATH: Lambda の read-only FS 制約に合わせ /tmp をデフォルト指定
#   （ローカル永続化時は docker-compose.yml で /app/data/shiori.db へ上書き、
#    本番永続化時は DATABASE_URL を設定して Neon PostgreSQL + pgvector へ接続）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    PORT=8000 \
    AWS_LWA_PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/api/health \
    SQLITE_DB_PATH=/tmp/shiori.db

WORKDIR /app

# Python 最小依存（5 パッケージ）のみをインストール
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# バックエンド本体、PostgreSQL マイグレーション SQL、ビルド済みフロントエンド成果物をコピー
COPY backend/ ./backend/
COPY migrations/ ./migrations/
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# AWS Lambda の任意非 root UID 実行に対応するため、読み取り・実行権限を付与
RUN chmod -R a+rX /app /opt/extensions \
    && chmod a+rx /opt/extensions/lambda-adapter

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
