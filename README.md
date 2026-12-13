# 旅行のしおり＋RAGアプリ

## アプリの目的

Walica のようにアカウント登録なし・URL 共有ですぐに使える「旅行のしおり」アプリに、旅行メモを対象とした RAG（検索拡張生成）検索を組み合わせた Web アプリです。

旅程や持ち物リストを同行者と手軽に共有しつつ、「行きたいと言っていたカフェどこだっけ？」「雨の日の代替案あった？」といった曖昧な自然言語の質問から、自由記述の旅行メモを素早く探し出せる体験を目指します。

## シンプル＆軽量アーキテクチャ（プランA：単一 DB・依存 5 パッケージ・単一 Dockerfile）

本番で不要になった `chromadb` と内蔵 ONNX モデル（`all-MiniLM-L6-v2`）を完全撤去し、**DB 1 つ＋最小依存 5 パッケージ＋単一 `Dockerfile`** の見通しの良い構成へシンプル化しました。

| 対象データ | 本番（`DATABASE_URL` 設定時） | ローカル／オフラインテスト（未設定時） | 役割 |
| --- | --- | --- | --- |
| 旅程・予定・持ち物・自由メモ | **Neon PostgreSQL**（単一 DB） | **SQLite**（単一 DB） | 構造化データと自由メモ＋埋め込みベクトルを 1 つの DB で原子的管理（二重書き込みなし） |
| 384 次元ベクトル＆RAG 検索 | **Gemini Embedding API (`gemini-embedding-001`, 384 次元) + Neon `pgvector` + 日本語 BM25 (RRF) + Gemini** | **SQLite (`embedding` JSON) + 日本語 BM25 (RRF) + Gemini** | `notes.embedding` のコサイン距離と日本語 Sparse BM25 のハイブリッド検索＋関連度しきい値によるハルシネーション抑止（`GEMINI_API_KEY` 未設定時も BM25 のみで安全動作） |

### 軽量化＆高速化の実測効果（Before → After）

| 指標 | Before（ChromaDB + ONNX 内蔵） | After（プランA：Gemini Embedding + 単一 DB） | 改善幅 |
| --- | ---: | ---: | ---: |
| **直接 Python 依存数** (`backend/requirements.txt`) | 6 パッケージ（`chromadb` 含む） | **5 パッケージ**（推移依存込み 36 パッケージ） | `chromadb` / ONNX 撤去 |
| **Docker イメージサイズ（展開後 / `arm64`）** | 1.06 GB | **314 MB** | **-70.4%（-746 MB）** |
| **Docker イメージサイズ（圧縮 / ECR 目安）** | 255 MB | **63.8 MB** | **-75.0%（-191 MB）** |
| **Lambda サンドボックス起動時間（`/api/health`）** | 数秒（ONNX 読み込み含む） | **696.5 ms（約 0.7 秒）** | 大幅高速化 |
| **オフライン検索平均レイテンシ（24 問実測）** | 45.90 ms | **1.10 ms** | **約 42 倍高速化** |
| **コンテナ／デプロイ設定ファイル数** | 4 ファイル（`Dockerfile` / `Dockerfile.lambda` / `docker-compose.yml` / `render.yaml`） | **2 ファイル**（単一 `Dockerfile` / `docker-compose.yml`） | 半減 |

## フォルダ構成

```text
.
├── .github/
│   └── workflows/
│       └── ci-cd.yml     # GitHub Actions CI/CD（テスト・RAG評価・ビルド検証・OIDC 経由の AWS Lambda 自動デプロイ）
├── backend/
│   ├── main.py           # FastAPI 本体（API + ビルド済みフロントエンド配信）
│   ├── database.py       # 単一 DB 接続・初期化・CRUD（Neon PostgreSQL + pgvector / SQLite 自動切替）
│   ├── migrate.py        # Neon PostgreSQL 用マイグレーション実行スクリプト（Direct 接続優先）
│   ├── rag.py            # Gemini Embedding API（384次元）＋ハイブリッド RAG 検索（pgvector / SQLite + 日本語 BM25 + RRF + 関連度しきい値 + Gemini）
│   ├── schemas.py        # リクエスト／レスポンスの型定義・入力文字数上限
│   ├── security.py       # レート制限・セキュリティヘッダー・サイズ上限・CORS・share_id 検証
│   └── requirements.txt  # 最小 5 パッケージ（fastapi / uvicorn / google-genai / python-dotenv / psycopg[binary]）
├── migrations/
│   └── 0001_init_pgvector.sql  # pgvector 拡張・テーブル（trips/schedules/packing_items/notes）・インデックスの冪等 DDL
├── eval/
│   ├── dataset.json          # 日本語評価ベンチマーク（京都2泊3日：メモ18件・質問24問・4カテゴリ）
│   ├── evaluate_rag.py       # Before/After 定量評価スクリプト（SQLite 単一 DB・オフライン再現可・--with-gemini 対応）
│   ├── results.json          # 実測評価の生データ（指標・カテゴリ別・全24問ログ）
│   └── evaluation_report.md  # 自動生成された詳細評価レポート
├── frontend/             # React + TypeScript（Vite）フロントエンド
├── tests/                # バックエンド自動テスト（28 件：SQLite / Gemini Embedding / PostgreSQL + pgvector 両対応）
├── Dockerfile            # ローカル Docker & AWS Lambda（arm64 / read-only / 非 root）共通の単一マルチステージ Dockerfile
├── .dockerignore         # Docker ビルド時の除外設定（.env / .neon などの混入防止）
├── docker-compose.yml    # ローカルで 1 コマンド起動するための設定
├── .env.example          # 環境変数のサンプル（GEMINI_API_KEY / GEMINI_EMBEDDING_MODEL / DATABASE_URL 等）
├── .gitignore
└── README.md
```

## Docker でローカル起動する（おすすめ・1コマンド）

Docker Desktop などが起動していれば、Python や Node.js の環境構築なしでそのままアプリ全体を動かせます。

1. （任意）Gemini による 384 次元意味検索・AI 回答や Neon PostgreSQL を使いたい場合は `.env.example` をコピーして設定します。
   ※ `.env` を作らなくても起動でき、SQLite ＋ 日本語 BM25 検索（フォールバック回答）で動作確認できます。

   ```bash
   cp .env.example .env
   # .env を開いて GEMINI_API_KEY（および任意で DATABASE_URL）を記入
   ```

2. 以下のコマンドでビルド＆起動します。

   ```bash
   docker compose up --build
   ```

3. ブラウザで `http://localhost:8000` を開くとアプリが表示されます。
   - API ドキュメント: `http://localhost:8000/docs`
   - ヘルスチェック: `http://localhost:8000/api/health`
   - `DATABASE_URL` 未設定時のローカル SQLite データは Docker の名前付きボリューム `shiori_data`（コンテナ内 `/app/data/shiori.db`）に保存されるため、コンテナを再起動しても消えません。
   - `.env` または `.env.local` に `DATABASE_URL` を設定すると、そのまま Neon PostgreSQL + `pgvector` に接続します。

4. 停止するときは `Ctrl+C` のあと以下を実行します（データごと初期化したい場合は `-v` を付けます）。

   ```bash
   docker compose down
   ```

## ローカルで直接開発する（Python + Vite）

コードを変更しながら開発したい場合は、バックエンドとフロントエンドをそれぞれ起動できます。

```bash
# バックエンドのセットアップと起動（最小 5 パッケージのみ！）
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload

# 別ターミナルでフロントエンドの起動（http://localhost:5173）
cd frontend
npm install
npm run dev
```

テストを実行する場合（`TestClient` 用の `httpx` のみ追加）：

```bash
pip install httpx
python -m unittest discover -s tests -v
```

## AWS Lambda（コンテナ＋Lambda Web Adapter）でサーバーレス公開する

統合された**単一の `Dockerfile`** は、ローカル Docker でも **AWS Lambda（`arm64` / ルート FS 読み取り専用 / 非 root 任意 UID）** でもそのまま動作します（AWS Lambda Web Adapter 約 3 MB を内蔵しており、ローカル Docker では実行されず無害・AWS Lambda でのみ自動起動します）。

### 構成図（本番：AWS Lambda + Neon PostgreSQL + `pgvector` + Gemini）

```text
ブラウザ
  ↓ HTTPS
AWS Lambda Function URL ＋ Lambda Web Adapter（ポート 8000 へ中継）
  ↓
FastAPI + React（frontend/dist）— コンテナイメージ 314 MB（圧縮 63.8 MB）
  ├── Neon PostgreSQL + pgvector（1つの DB に全データ統合・永続化）
  │     ├── 通常クエリ: DATABASE_URL（Pooled 接続 / -pooler + prepare_threshold=None）
  │     ├── DDL・マイグレーション: DATABASE_URL_UNPOOLED（Direct 接続）
  │     └── テーブル: trips / schedules / packing_items / notes（embedding vector(384)）
  └── Gemini API（GEMINI_API_KEY 設定時のみ）
        ├── 埋め込み: gemini-embedding-001（output_dimensionality=384, RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY）
        └── 回答生成: gemini-2.5-flash（関連メモヒット時のみ呼び出し）
```

### イメージのビルド方法とオプションの意味

```bash
docker buildx build \
  --platform linux/arm64 \
  --provenance=false \
  --sbom=false \
  -t travel-shiori-rag:latest \
  --load .
```

- **`--platform linux/arm64`**: AWS Lambda の ARM64（Graviton2）向けにビルドします。Apple Silicon Mac（M1〜M4）とアーキテクチャが一致するため高速にビルドでき、AWS 側の実行単価も安価です。
- **`--provenance=false --sbom=false`**: AWS Lambda が確実に受け取れる標準のコンテナマニフェスト形式にします。

### ローカルで Lambda と同じ制約で動作確認する

```bash
docker run --rm -p 18080:8000 \
  --read-only \
  --tmpfs /tmp:rw,size=512m \
  --user 12345:12345 \
  travel-shiori-rag:latest
```

起動後（約 0.7 秒）、`http://localhost:18080` で画面が表示され、`http://localhost:18080/api/health` が `{"status":"ok"}` を返せば OK です。

### 推奨 Lambda 設定

| 項目 | 推奨値 | 理由 |
| --- | --- | --- |
| アーキテクチャ | **`arm64`** | `linux/arm64` イメージと一致し、コスト・性能バランスが良い |
| メモリ | **`512MB` 〜 `1024MB`** | ChromaDB・ONNX Runtime 廃止によりメモリ消費が激減し、軽量設定で高速起動できる |
| タイムアウト | **`30秒`** | Gemini API の応答待ちでもタイムアウトしにくくするため |
| 環境変数 | **`DATABASE_URL` / `GEMINI_API_KEY`** | `DATABASE_URL` で Neon 永続化、`GEMINI_API_KEY` で 384 次元意味検索＋AI 回答を有効化（未設定でも安全フォールバック） |

※ `PORT=8000` / `AWS_LWA_PORT=8000` / `AWS_LWA_READINESS_CHECK_PATH=/api/health` / `HOME=/tmp` / `SQLITE_DB_PATH=/tmp/shiori.db` は `Dockerfile` にデフォルト設定済みです。

## CI/CD（GitHub Actions ＋ GitHub OIDC 自動デプロイ）

[`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) により、PR 時点の自動検証（CI）から `main` マージ後の AWS Lambda 自動更新・ヘルスチェック（CD）までを自動化しています。すべて標準の無料ランナー（`ubuntu-latest`）のみで完結するため、Private リポジトリでも無料枠内（月 2,000 分・0 円）で運用できます。

### PR 時（CI のみ）と `main` push 時（CI → CD）の流れ

```text
[Pull Request (→ main)] ── 無料枠節約のため CI のみ実行（古い PR 実行は自動キャンセル）
  ├── backend-test   : Python 3.13 / ユニットテスト 28 件 ＋ RAG 評価（回帰チェック）
  ├── frontend-build : Node 22 / TypeScript 型チェック（tsc --noEmit）＋ Vite ビルド
  └── docker-check   : Dockerfile のビルド検証（ECR へは push しない）

[main ブランチ push / 手動 workflow_dispatch] ── デプロイ中は中断せず安全に完走
  ├── backend-test   : Python 3.13 / ユニットテスト 28 件 ＋ RAG 評価（回帰チェック）
  └── frontend-build : Node 22 / TypeScript 型チェック ＋ Vite ビルド
          │
          ▼（上記 2 ジョブがすべて合格したときのみ実行・重複 Docker ビルドを回避）
      deploy（GitHub OIDC 認証）
          ├── 1. GitHub OIDC で AWS から一時認証情報を取得（アクセスキー不要）
          ├── 2. QEMU + Buildx で linux/arm64 イメージをビルド（provenance/sbom=false）
          ├── 3. Amazon ECR へ :latest と :<commit-sha> を push
          ├── 4. aws lambda update-function-code でイメージのみ更新（環境変数には触れない）
          └── 5. （任意）本番 /api/health の 200 OK 疎通確認
```

### なぜ長期の AWS アクセスキーではなく「GitHub OIDC」を使うのか？

従来の CI/CD では IAM ユーザーの長期アクセスキー（`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`）を GitHub Secrets に保存する方法が一般的でしたが、キー漏えい時の被害が大きく、定期的なローテーション運用も必要になります。本リポジトリでは **GitHub OIDC（OpenID Connect）** を採用し、以下の多層防御を実現しています。

- **長期クレデンシャル 0 個**：デプロイのたびに GitHub が発行する短命な OIDC トークンを AWS STS で一時認証情報へ交換するため、漏えいリスクのある固定キーを一切持ちません。
- **`main` ブランチ限定＆最小権限**：ワークフローのデフォルト権限は `contents: read` のみとし、`id-token: write` は `deploy` ジョブだけに限定しています。AWS 側の IAM ロール信頼ポリシーでも `main` ブランチからの実行のみを許可する設計です。
- **本番の秘密環境変数（`GEMINI_API_KEY` / `DATABASE_URL`）を変更不可**：デプロイジョブは `aws lambda update-function-code` のみを呼び出し、`update-function-configuration` は一切使いません。IAM 権限としてもコード更新のみに絞れるため、CI/CD 経由で本番の API キーや DB 接続先が読み取られたり書き換えられたりするリスクを防ぎます。
- **YAML にアカウント情報をハードコードしない**：AWS アカウント ID や IAM ロール ARN はワークフローに直書きせず、すべて GitHub Secrets から読み込むため、将来リポジトリを Public 公開しても安全です。

### 必要な GitHub 設定（Secrets / Variables）

GitHub リポジトリの **Settings → Secrets and variables → Actions** で以下を設定します。

| 種別 | 名前 | 必須 / 任意 | 役割 |
| --- | --- | --- | --- |
| **Repository Secret** | `AWS_DEPLOY_ROLE_ARN` | **自動デプロイ時は必須** | GitHub OIDC 経由で AssumeRole するデプロイ専用 IAM ロールの ARN（未設定時は警告を出して安全にスキップします） |
| **Repository Variable** | `LAMBDA_HEALTHCHECK_URL` | 任意 | 本番 Lambda Function URL（例: `https://<id>.lambda-url.ap-northeast-1.on.aws`）。設定しておくと、デプロイ完了後に `<URL>/api/health` が `200 OK` を返すことまで自動確認します |

## データ永続化と DB 1 本化（Neon PostgreSQL + `pgvector`）

環境変数 **`DATABASE_URL`** の有無だけで自動的に切り替わります（コード変更不要）。

| 環境変数 `DATABASE_URL` | 動作モード | 構造化データ・自由メモ | ベクトル検索 | 主な用途 |
| --- | --- | --- | --- | --- |
| **未設定（空）** | ローカルモード | SQLite（`SQLITE_DB_PATH`） | SQLite `notes.embedding`（任意 JSON）＋ Python コサイン距離 ＋ 日本語 BM25 | オフライン開発・ユニットテスト・RAG 評価スクリプト |
| **設定あり** | Neon 本番モード | Neon PostgreSQL | Neon `pgvector`（`notes.embedding vector(384)`, `<=>`）＋ 日本語 BM25 | AWS Lambda 等の本番永続運用 |

### Pooled 接続 vs Direct 接続の使い分け

1. **`DATABASE_URL`（Pooled 接続 / ホスト名に `-pooler` を含む）**
   - アプリの通常リクエスト（CRUD・RAG 検索）に使用します。`backend/database.py` では PgBouncer の `prepared statement already exists` を防ぐため、必ず `psycopg.connect(..., prepare_threshold=None)` を指定しています。
2. **`DATABASE_URL_UNPOOLED`（Direct 接続 / `-pooler` なし）**
   - `CREATE EXTENSION IF NOT EXISTS vector;` や `CREATE TABLE` などの **マイグレーション（DDL）** に優先使用します（未指定時は `DATABASE_URL` へフォールバック）。

### マイグレーション手順（冪等・既存 Neon 本番スキーマと 100% 互換）

```bash
python -m backend.migrate
```

アプリ起動時（`database.init_db()`）は、既にテーブルが存在していれば軽量チェック（`to_regclass`）だけで即座にスキップするため、Lambda のコールドスタート負荷を最小限に抑えます。

## セキュリティ設計（URL 共有と安全対策）

アカウント登録なしの URL 共有アプリをインターネット公開しても安心して運用できるよう、多層防御を実装しています。

| 対策領域 | 実装内容 | 守っているリスク |
| --- | --- | --- |
| **共有 URL の推測耐性・検索除外** | `share_id` を `secrets.token_urlsafe(16)`（128 bit・22 文字）に強化（既存の短い ID も互換取得可能）。不正形式は 400 で拒否。`noindex, nofollow` と `Referrer-Policy: no-referrer` を設定 | URL 総当たりによる他人のしおり閲覧、検索エンジン登録、共有 URL 漏えい |
| **レート制限（標準ライブラリのみ）** | `backend/security.py` にスライディングウィンドウ方式のレート制限を実装（RAG: IP 毎 10 回/分・全体 60 回/分、書き込み系: IP 毎 30 回/分、超過時 429 + `Retry-After`） | 連打やボットによるサーバー負荷、Gemini API 無料枠の枯渇 |
| **入力サイズ・件数上限** | Pydantic スキーマで前後空白トリムと文字数上限を統一。1 しおりあたりの登録件数上限（各 100 件、超過時 400）とボディサイズ上限（64 KB 超過時 413）を適用 | 巨大データ送信による DoS、DB 肥大化、LLM トークン消費増大 |
| **RAG プロンプトインジェクション対策** | `backend/rag.py` で (1) `system_instruction` と XML タグ（`<travel_notes>` / `<user_question>`）による構造分離＋エスケープ、(2) 制御文字除去と攻撃フレーズ検知、(3) コンテキスト上限（2,500 文字）と `max_output_tokens`（512）を設定 | 指示の上書き・システムプロンプト抽出・ハルシネーション誘発 |
| **CORS 引き締め＆セキュリティヘッダー** | 環境変数 `ALLOWED_ORIGINS` で制限。全レスポンスに `X-Content-Type-Options` / `X-Frame-Options` / `Referrer-Policy`、画面配信に `Content-Security-Policy` を付与 | 外部サイトからの不正 API 呼び出し、クリックジャッキング、XSS |

## RAG 精度検証と改善（Before / After）

「京都2泊3日グループ旅行」の日本語ベンチマーク（自由メモ 18 件・評価質問 24 問・4 カテゴリ、`eval/dataset.json`）を用い、再現可能な評価スクリプト（`eval/evaluate_rag.py`）で定量評価しています。

### 実測結果とアーキテクチャ進化の推移

| 世代・検索方式 | Recall@1 | Recall@3 | MRR@3 | 記載なし正答率 | 平均検索レイテンシ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 6 Before: ChromaDB (`all-MiniLM-L6-v2`) のみ・しきい値なし | 50.0% (9/18) | 72.2% (13/18) | 0.593 | 0.0% (0/6) | 47.44 ms |
| Step 6 After: ChromaDB + 日本語 BM25 + RRF + しきい値 | 100.0% (18/18) | 100.0% (18/18) | 1.000 | 100.0% (6/6) | 45.90 ms |
| プランA Before: 単純部分一致ベースライン（しきい値なし） | 94.4% (17/18) | 100.0% (18/18) | 0.963 | 0.0% (0/6) | 0.07 ms |
| **プランA After: 単一 DB + 日本語 BM25 + 関連度しきい値（オフライン）** | **100.0% (18/18)** | **100.0% (18/18)** | **1.000** | **100.0% (6/6)** | **1.10 ms** |

※ 本番・オンライン（`GEMINI_API_KEY` 設定時）では、ここに **Gemini Embedding API（`gemini-embedding-001` / 384 次元 / `RETRIEVAL_DOCUMENT`・`RETRIEVAL_QUERY`）＋ `pgvector` コサイン距離**が RRF 融合で加わり、語彙が重ならない日本語の言い換え・意味検索までカバーします。

### 評価の再現コマンド

```bash
# オフライン再現（API キー・ChromaDB 不要、eval/results.json と eval/evaluation_report.md を再生成）
python eval/evaluate_rag.py

# （任意）GEMINI_API_KEY 設定時に Gemini Embedding 384次元ハイブリッド＆実回答もあわせて検証
python eval/evaluate_rag.py --with-gemini
```

全 24 問の詳細実測ログは [eval/evaluation_report.md](eval/evaluation_report.md) および [eval/results.json](eval/results.json) に保存しています。

## 開発ステップ

1. **プロジェクト雛形作成**（✅ 完了）: リポジトリ構成・要件・README を整備
2. **バックエンド API**（✅ 完了）: FastAPI によるしおり CRUD・自由メモ・RAG 検索 API を実装
3. **最小フロントエンド**（✅ 完了）: React + TypeScript（Vite）で旅程・持ち物・メモ・RAG 検索 UI を作成し、FastAPI から `frontend/dist` を配信
4. **Docker 化と早期デプロイ準備**（✅ 完了）: マルチステージ `Dockerfile`、`docker-compose.yml`、`/api/health` を整備
5. **URL 共有と安全対策**（✅ 完了）: 128 bit 共有 ID、検索除外、レート制限、入力／件数／ボディサイズ制限、RAG プロンプトインジェクション対策、CORS 引き締め、セキュリティヘッダーを実装
6. **精度検証と改善**（✅ 完了）: 日本語ベンチマーク（18 メモ・24 問）を構築し、ハイブリッド検索＋関連度しきい値によるハルシネーション抑止を実装・定量評価
7. **データ永続化と DB 1 本化**（✅ 完了）: Neon PostgreSQL + `pgvector` による単一 DB 永続化・Pooled/Direct 接続使い分け・冪等マイグレーションを実装
8. **シンプル化＆高速化（プランA）**（✅ 完了）: `chromadb` と内蔵 ONNX モデルを完全削除し、Gemini Embedding API（384 次元・既存 `vector(384)` スキーマ 100% 互換）へ統一。依存を最小 5 パッケージへ削減し、`Dockerfile.lambda` / `render.yaml` を廃止して単一 `Dockerfile` へ統合（イメージ 1.06 GB → 314 MB、圧縮 255 MB → 63.8 MB、起動 696.5 ms）
9. **CI/CD 自動化（GitHub Actions ＋ GitHub OIDC）**（✅ 完了）: PR 時の自動テスト・RAG 回帰評価・フロントエンドビルド・Docker 検証と、`main` push 時の GitHub OIDC によるアクセスキー不要の AWS Lambda（`linux/arm64`）自動デプロイ・`/api/health` 疎通確認ワークフローを整備
