# 旅行のしおり＋RAGアプリ

## アプリの目的

Walica のようにアカウント登録なし・URL 共有ですぐに使える「旅行のしおり」アプリに、旅行メモを対象とした RAG（検索拡張生成）検索を組み合わせた Web アプリです。

旅程や持ち物リストを同行者と手軽に共有しつつ、「行きたいと言っていたカフェどこだっけ？」「雨の日の代替案あった？」といった曖昧な自然言語の質問から、自由記述の旅行メモを素早く探し出せる体験を目指します。

## 技術・データの役割分担

用途に応じてデータストアを明確に分離します。

| 対象データ | 担当技術 | 役割 |
| --- | --- | --- |
| 旅程・予定・持ち物リストなどの構造化データ | **SQLite** | 正確な CRUD・一覧表示・日時順ソートなど、厳密さが求められるデータ管理 |
| 自由メモ・行きたい場所のメモ・下調べ情報など | **ChromaDB + Gemini** | ベクトル検索による曖昧検索（ChromaDB）と、検索結果をもとにした自然言語での回答生成（Gemini） |

## フォルダ構成

```text
.
├── backend/
│   ├── main.py           # FastAPI 本体（API + ビルド済みフロントエンド配信）
│   ├── database.py       # SQLite 接続・初期化・CRUD・件数上限・共有 ID 生成
│   ├── rag.py            # ChromaDB + Gemini による自由メモの RAG 検索（プロンプトインジェクション対策含む）
│   ├── schemas.py        # リクエスト／レスポンスの型定義・入力文字数上限
│   ├── security.py       # レート制限・セキュリティヘッダー・サイズ上限・CORS・share_id 検証
│   └── requirements.txt  # Python 依存ライブラリ
├── frontend/             # React + TypeScript（Vite）フロントエンド
├── tests/                # バックエンド自動テスト
├── Dockerfile            # マルチステージビルド（Node でビルド → Python で実行）
├── Dockerfile.lambda     # AWS Lambda（コンテナ＋Lambda Web Adapter＋ONNXモデル内蔵）用 Dockerfile
├── .dockerignore         # Docker ビルド時の除外設定（.env などの混入防止）
├── docker-compose.yml    # ローカルで 1 コマンド起動するための設定
├── render.yaml           # Render への早期デプロイ用 Blueprint 設定
├── .env.example          # 環境変数のサンプル
├── .gitignore
└── README.md
```

## Docker でローカル起動する（おすすめ・1コマンド）

Docker Desktop などが起動していれば、Python や Node.js の環境構築なしでそのままアプリ全体を動かせます。

1. （任意）Gemini による AI 回答を使いたい場合は `.env.example` をコピーして `GEMINI_API_KEY` を設定します。
   ※ `.env` を作らなくても起動でき、ChromaDB の関連メモ検索（フォールバック回答）で動作確認できます。

   ```bash
   cp .env.example .env
   # .env を開いて GEMINI_API_KEY に取得したキーを記入
   ```

2. 以下のコマンドでビルド＆起動します。

   ```bash
   docker compose up --build
   ```

3. ブラウザで `http://localhost:8000` を開くとアプリが表示されます。
   - API ドキュメント: `http://localhost:8000/docs`
   - ヘルスチェック: `http://localhost:8000/api/health`
   - データ（SQLite・ChromaDB）は Docker の名前付きボリューム `shiori_data`（コンテナ内 `/app/data`）に保存されるため、コンテナを再起動しても消えません。

4. 停止するときは `Ctrl+C` のあと以下を実行します（データごと初期化したい場合は `-v` を付けます）。

   ```bash
   docker compose down
   ```

## ローカルで直接開発する（Python + Vite）

コードを変更しながら開発したい場合は、バックエンドとフロントエンドをそれぞれ起動できます。

```bash
# バックエンドのセットアップと起動
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload

# 別ターミナルでフロントエンドの起動（http://localhost:5173）
cd frontend
npm install
npm run dev
```

テストを実行する場合：

```bash
python -m unittest discover -s tests -v
```

## クラウドへの早期デプロイ手順（Render）

このリポジトリには `Dockerfile` と `render.yaml` が含まれているため、Render へ数クリックで公開できます（Fly.io / Railway / Google Cloud Run など、`Dockerfile` と `PORT` 環境変数に対応した他のクラウドでもそのまま動かせます）。

1. GitHub にこのリポジトリを push します。
2. [Render](https://render.com/) にログインし、画面右上の **「New +」→「Blueprint」** を選択します。
3. GitHub リポジトリを選択すると、`render.yaml` が自動で読み込まれます。
4. 環境変数の入力欄で **`GEMINI_API_KEY`** に Google AI Studio で取得した API キーを入力します（未設定のままでもフォールバックモードで動作します）。
5. **「Apply」** をクリックすると Docker ビルドが始まり、`/api/health` の確認が通ると公開 URL（`https://xxxx.onrender.com`）からアクセスできるようになります。

### Render 無料プラン（Free）の注意点

- **スリープ（コールドスタート）**: 無料プランでは約 15 分間アクセスがないとコンテナが自動停止します。次にアクセスした際、起動完了まで数十秒ほど待ち時間が発生します。
- **データのリセット**: 無料プランには永続ディスク（Persistent Disk）を接続できないため、**再デプロイやコンテナ再起動のたびに `/app/data` 内の SQLite・ChromaDB のデータは初期化されます**。
  - 早期公開・動作確認・デモ用途にはそのまま使えますが、本番運用でデータを永続化したい場合は、Render の有料プランで `/app/data` に Persistent Disk を追加するか、外部データベースへの移行を検討してください。

## AWS Lambda（コンテナ＋Lambda Web Adapter）でサーバーレス公開する

既存の FastAPI + React アプリを、**AWS Lambda のコンテナイメージ**と **AWS Lambda Web Adapter** を組み合わせて、ほぼ 0 円のサーバーレス構成で公開できます（専用の `Dockerfile.lambda` を用意しています）。

### 構成図

```text
ブラウザ
  ↓ HTTPS
Lambda Function URL（公開 URL）
  ↓
AWS Lambda Web Adapter（/opt/extensions/lambda-adapter）
  ↓ localhost:8080 へ中継
FastAPI + React（frontend/dist）
  ├── SQLite / ChromaDB（/tmp に保存）
  ├── ONNX 埋め込みモデル（イメージ内 /opt/chroma_cache から読み取り専用で参照）
  └── Gemini API（GEMINI_API_KEY 設定時のみ呼び出し）
```

### イメージのビルド方法とオプションの意味

AWS Lambda 向けに `Dockerfile.lambda` をビルドするときは、次のコマンドを使います。

```bash
docker buildx build \
  --platform linux/arm64 \
  --provenance=false \
  -f Dockerfile.lambda \
  -t travel-shiori-rag:lambda \
  --load .
```

- **`--platform linux/arm64`**: AWS Lambda の ARM64（Graviton2）向けにビルドします。Apple Silicon Mac（M1〜M4）とアーキテクチャが一致するため高速にビルドでき、AWS 側の実行単価も x86_64 より安価です。
- **`--provenance=false`**: 最近の Docker（BuildKit）はデフォルトで OCI の来歴情報（provenance attestation）を含むマニフェスト形式を出力しますが、AWS Lambda はこの形式をそのまま読み込めずエラーになることがあります。`--provenance=false` を付けることで、Lambda が確実に受け取れる標準のコンテナマニフェスト形式にします。
- **`-f Dockerfile.lambda`**: ローカル・Render 用の `Dockerfile` とは別に、Lambda Web Adapter と事前ダウンロード済み ONNX 埋め込みモデルを組み込んだ Lambda 専用定義を使います。

### ローカルで Lambda と同じ制約で動作確認する

AWS へアップロードする前に、Lambda と同じ制約（ルート FS 読み取り専用・`/tmp` のみ書き込み可・任意の非 root UID 実行）で動作確認できます。

```bash
docker run --rm -p 18080:8080 \
  --read-only \
  --tmpfs /tmp:rw,size=512m \
  --user 12345:12345 \
  travel-shiori-rag:lambda
```

起動後、`http://localhost:18080` で画面が表示され、`http://localhost:18080/api/health` が `{"status":"ok"}` を返せば OK です。

### 推奨 Lambda 設定

ECR にイメージを push し、Lambda 関数（コンテナイメージ）＋ **Function URL（認証タイプ: `NONE`）** を作成する際の推奨設定です。

| 項目 | 推奨値 | 理由 |
| --- | --- | --- |
| アーキテクチャ | **`arm64`** | `linux/arm64` イメージと一致し、コスト・性能バランスが良い |
| メモリ | **`1536MB` 〜 `2048MB`** | FastAPI + ChromaDB + ONNX Runtime の読み込みとコールドスタート短縮のため（メモリに比例して CPU も強化されます） |
| タイムアウト | **`30秒`** | コールドスタートや Gemini API 応答待ちでもタイムアウトしにくくするため |
| 環境変数 | **`GEMINI_API_KEY`** | Google AI Studio の API キー（未設定でも ChromaDB のフォールバック検索で動作） |

※ `PORT` / `AWS_LWA_PORT` / `AWS_LWA_READINESS_CHECK_PATH` / `SQLITE_DB_PATH` / `CHROMA_DB_PATH` / `CHROMA_CACHE_DIR` は `Dockerfile.lambda` にデフォルト設定済みです。

### AWS Lambda 利用時の注意点と料金目安

- **コールドスタート**: しばらくアクセスがない後の初回リクエストでは、コンテナの起動と FastAPI・ChromaDB 初期化のため数秒の待ち時間が発生します（ONNX 埋め込みモデルはイメージ内に事前組み込みしているため、起動時の外部ダウンロードは発生しません）。
- **データは一時保存（`/tmp`）**: Lambda の書き込み領域は `/tmp` のみのため、**コンテナの自動回収や再デプロイ・スケールアウトが起きると SQLite・ChromaDB のデータは初期化されます**。デモ・個人利用・動作確認には十分ですが、本番で永続化したい場合は外部 DB（RDS / DynamoDB / Turso / S3 等）への移行を検討してください。
- **料金目安（ほぼ 0 円）**:
  - **AWS Lambda**: 月 100 万リクエスト・400,000 GB-秒の永久無料枠に収まる範囲であれば **0 円** です。
  - **Amazon ECR**: コンテナイメージの保存料が 1GB あたり月約 0.10 USD のため、本アプリのイメージ 1 世代分なら **月十数円程度** で維持できます（古いイメージはライフサイクルポリシーで自動削除すると安心です）。

## セキュリティ設計（ステップ5：URL 共有と安全対策）

アカウント登録なしの URL 共有アプリをインターネット公開しても安心して運用できるよう、実用的な多層防御を実装しています。

| 対策領域 | 実装内容 | 守っているリスク |
| --- | --- | --- |
| **共有 URL の推測耐性・検索除外** | `share_id` を `secrets.token_urlsafe(16)`（128 bit・22 文字）に強化（既存の短い ID も互換取得可能）。不正形式の `share_id` は 400 で拒否。HTML メタタグとレスポンスヘッダーに `noindex, nofollow`（`/trips/`・`/api/`）と `Referrer-Policy: no-referrer` を設定 | URL 総当たり（推測）による他人のしおり閲覧、検索エンジンへの意図しない登録、外部リンク遷移時の共有 URL 漏えい |
| **レート制限（標準ライブラリのみ）** | `backend/security.py` にスライディングウィンドウ方式のレート制限を実装。`X-Forwarded-For` の先頭 IP を優先取得し、超過時は HTTP `429` と `Retry-After` ヘッダー・日本語メッセージを返却（RAG 検索: IP 毎 10 回/分・全体 60 回/分、書き込み系: IP 毎 30 回/分。環境変数で調整可） | 連打やボットによるサーバー負荷、Gemini API 無料枠の枯渇・課金事故 |
| **入力サイズ・件数上限** | Pydantic スキーマで全項目の前後空白トリムと文字数上限を統一（しおりタイトル 100 文字、自由メモ 1,000 文字、RAG 質問 300 文字、`top_k` 1〜5 など）。1 しおりあたりの登録件数上限（予定・持ち物・メモ各 100 件、超過時 400）と、リクエスト本文サイズ上限（64 KB 超過時 413）を追加 | 巨大データ送信によるメモリ圧迫（DoS）、DB 肥大化、LLM トークン消費増大 |
| **RAG プロンプトインジェクション対策** | `backend/rag.py` で (1) `system_instruction` と XML タグ（`<travel_notes>` / `<user_question>`）による構造分離＋山括弧エスケープ、(2) 制御文字除去と明らかな攻撃フレーズ検知（検知時は Gemini を呼ばず安全応答）、(3) 入力コンテキスト上限（2,500 文字）と `max_output_tokens`（512）を設定 | 指示の上書き・システムプロンプト抽出・ハルシネーション誘発・API コスト増大 |
| **CORS 引き締め＆セキュリティヘッダー** | `allow_origins=["*"]` を廃止し環境変数 `ALLOWED_ORIGINS` で制限（未指定時はローカル開発オリジンのみ）。全レスポンスに `X-Content-Type-Options: nosniff` / `X-Frame-Options: DENY` / `Referrer-Policy: no-referrer`、画面配信（`/`・`/trips/...`）に `Content-Security-Policy` を付与（`/docs`・`/redoc`・`/openapi.json` は Swagger UI 保護のため除外） | 悪意ある外部サイトからの不正 API 呼び出し、クリックジャッキング、XSS・MIME スニッフィング |

### サーバーレス環境（AWS Lambda）でのレート制限の限界と今後の拡張案

- `backend/security.py` のレート制限は、外部依存を増やさず学習・個人公開ですぐに動かせるよう**プロセス内メモリ（インメモリ）**で管理しています。
- AWS Lambda のように同時アクセスで複数コンテナへスケールアウトする環境では、カウントは**各インスタンス単位**になり、インスタンスを跨いだ厳密な合算制限にはなりません。
- 本番トラフィックが増える場合は、前段に **Amazon API Gateway（スロットリング／使用量プラン）** や **AWS WAF（レートベースルール）** を置くか、**Redis / Upstash** などの外部インメモリストアへカウントを集約する構成へ拡張します。

## 開発ステップ

1. **プロジェクト雛形作成**（完了）: リポジトリ構成・要件・README を整備
2. **バックエンド API**（完了）: FastAPI で SQLite（予定・持ち物）および ChromaDB + Gemini（自由メモの登録・RAG 検索）を実装
3. **最小フロントエンド**（完了）: React + TypeScript（Vite）で旅程・持ち物の管理と RAG 検索 UI を作成し、FastAPI から `frontend/dist` を配信
4. **Docker 化と早期デプロイ準備**（完了）: マルチステージ `Dockerfile`、`Dockerfile.lambda`、`docker-compose.yml`、`render.yaml`、`/api/health` を整備
5. **URL 共有と安全対策**（完了）: 128 bit 共有 ID、検索エンジン除外、レート制限、入力／件数／ボディサイズ制限、RAG プロンプトインジェクション対策、CORS 引き締め、セキュリティヘッダーを実装
6. **精度検証**（今後）: 旅行メモのテストデータを用いて RAG の検索精度・回答品質（ハルシネーション抑制やチャンク設計など）を検証・改善する
