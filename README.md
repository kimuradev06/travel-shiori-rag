# 旅行のしおり＋RAGアプリ

## アプリの目的

Walica のようにアカウント登録なし・URL 共有ですぐに使える「旅行のしおり」アプリに、旅行メモを対象とした RAG（検索拡張生成）検索を組み合わせた Web アプリです。

旅程や持ち物リストを同行者と手軽に共有しつつ、「行きたいと言っていたカフェどこだっけ？」「雨の日の代替案あった？」といった曖昧な自然言語の質問から、自由記述の旅行メモを素早く探し出せる体験を目指します。

## 技術・データの役割分担

本番・永続化環境では **Neon（サーバーレス PostgreSQL + `pgvector`）1 つに DB を統合**し、ローカル開発・オフラインテスト時は `DATABASE_URL` 未設定のまま **SQLite + ChromaDB** へ自動フォールバックします。

| 対象データ | 本番（`DATABASE_URL` 設定時） | ローカル／CI（未設定時） | 役割 |
| --- | --- | --- | --- |
| 旅程・予定・持ち物リストなどの構造化データ | **Neon PostgreSQL** | **SQLite** | 正確な CRUD・一覧表示・日時順ソートなど、厳密さが求められるデータ管理 |
| 自由メモ・384次元ベクトル・RAG 検索 | **Neon PostgreSQL (`pgvector`) + 日本語 BM25 (RRF) + Gemini** | **ChromaDB + 日本語 BM25 (RRF) + Gemini** | `notes.embedding`（`vector(384)`）のコサイン距離 `<=>` と日本語 Sparse BM25 のハイブリッド検索＋関連度しきい値による高精度検索と、Gemini による根拠ベースの回答生成 |

## フォルダ構成

```text
.
├── backend/
│   ├── main.py           # FastAPI 本体（API + ビルド済みフロントエンド配信）
│   ├── database.py       # DB 接続・初期化・CRUD（Neon PostgreSQL + pgvector / SQLite 自動切替）
│   ├── migrate.py        # Neon PostgreSQL 用マイグレーション実行スクリプト（Direct 接続優先）
│   ├── rag.py            # 384次元埋め込み（ONNX）＋ハイブリッド RAG 検索（pgvector / ChromaDB + 日本語 BM25 + RRF + 関連度しきい値 + Gemini）
│   ├── schemas.py        # リクエスト／レスポンスの型定義・入力文字数上限
│   ├── security.py       # レート制限・セキュリティヘッダー・サイズ上限・CORS・share_id 検証
│   └── requirements.txt  # Python 依存ライブラリ（psycopg[binary] 含む）
├── migrations/
│   └── 0001_init_pgvector.sql  # pgvector 拡張・テーブル（trips/schedules/packing_items/notes）・インデックスの冪等 DDL
├── eval/
│   ├── dataset.json          # 日本語評価ベンチマーク（京都2泊3日：メモ18件・質問24問・4カテゴリ）
│   ├── evaluate_rag.py       # Before/After 定量評価スクリプト（オフライン再現可・--with-gemini 対応）
│   ├── results.json          # 実測評価の生データ（指標・カテゴリ別・全24問ログ）
│   └── evaluation_report.md  # 自動生成された詳細評価レポート
├── frontend/             # React + TypeScript（Vite）フロントエンド
├── tests/                # バックエンド自動テスト（27件：ローカル SQLite + ChromaDB ＆ PostgreSQL + pgvector 両対応）
├── Dockerfile            # マルチステージビルド（Node でビルド → Python で実行）
├── Dockerfile.lambda     # AWS Lambda（コンテナ＋Lambda Web Adapter＋ONNXモデル内蔵）用 Dockerfile
├── .dockerignore         # Docker ビルド時の除外設定（.env / .neon などの混入防止）
├── docker-compose.yml    # ローカルで 1 コマンド起動するための設定
├── render.yaml           # Render への早期デプロイ用 Blueprint 設定
├── .env.example          # 環境変数のサンプル（DATABASE_URL / DATABASE_URL_UNPOOLED 等）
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

## RAG 精度検証と改善（Before / After）

RAG は「動くものを作って終わり」ではなく、**定量評価 → 課題特定 → 仮説に基づく改善 → 再実測**のサイクルを回して初めて品質を担保できます。本リポジトリでは、実運用を想定した日本語ベンチマークを構築し、再現可能な評価スクリプト（`eval/evaluate_rag.py`）で Before / After を実測しました。

### 評価データセット概要（`eval/dataset.json`）

- **シナリオ**: 「京都2泊3日グループ旅行」のリアルな共有しおり
- **自由メモ**: **18 件**（新幹線便名・集合場所・ホテルチェックイン／キャンセル規定・雨天代替案・食物アレルギー・飲食店予約・お土産・予算精算・移動手段・コインロッカー・拝観時間・着物レンタル・服装／持ち物・常備薬・Wi-Fi／写真共有）
- **評価質問**: **24 問**（4 カテゴリ × 各 6 問、`top_k = 3` で評価）
  - `exact`（6 問）: 固有名詞・数字・直接キーワード（例：「行きに乗る新幹線はのぞみ何号？」「阿闍梨餅はどこで買える？」）
  - `paraphrase`（6 問）: 言い換え・あいまい表現（例：「天気が悪くて雨が降ったらどこに行く？」「宿を直前で取り消すとキャンセル料はどれくらいかかる？」）
  - `detail`（6 問）: 細部・条件確認（例：「1日目の集合場所と時間はどこ？」「食べられない食材がある人やアレルギーの注意点は？」）
  - `unanswerable`（6 問）: **メモに記載がない質問＝ハルシネーション誘発テスト**（例：「ホテルに大浴場やサウナはありますか？」「帰りの飛行機の便名と搭乗口は？」「パスポートやビザは必要ですか？」）

### 実測結果の比較（Before vs After）

- **Before (`vector_only`)**: ChromaDB デフォルト埋め込みモデル（`all-MiniLM-L6-v2`）のみ・関連度しきい値なし
- **After (`hybrid`)**: Dense Vector（ChromaDB）＋ 軽量日本語 Sparse BM25 ＋ RRF 融合 ＋ 関連度しきい値（ゲート）

| 評価指標 | Before (`vector_only`) | After (`hybrid`) | 改善幅 |
| --- | ---: | ---: | ---: |
| **Recall@1**（1 位に正解メモ） | 50.0% (9/18) | **100.0%** (18/18) | **+50.0pt** |
| **Recall@3**（上位 3 件に正解メモ） | 72.2% (13/18) | **100.0%** (18/18) | **+27.8pt** |
| **MRR@3**（平均逆順位） | 0.593 | **1.000** | **+0.407** |
| **記載なし正答率**（誤引用・ハルシネーション抑止） | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |
| **平均検索レイテンシ** | 47.44 ms | 45.90 ms | -1.54 ms |

#### カテゴリ別スコア

| カテゴリ | 問数 | 評価指標 | Before (`vector_only`) | After (`hybrid`) | 改善幅 |
| --- | ---: | --- | ---: | ---: | ---: |
| 固有名詞・直接キーワード (`exact`) | 6 | Recall@3 (Recall@1) | 83.3% (50.0%) | **100.0%** (**100.0%**) | **+16.7pt** |
| 言い換え・あいまい表現 (`paraphrase`) | 6 | Recall@3 (Recall@1) | 66.7% (66.7%) | **100.0%** (**100.0%**) | **+33.3pt** |
| 細部・条件確認 (`detail`) | 6 | Recall@3 (Recall@1) | 66.7% (33.3%) | **100.0%** (**100.0%**) | **+33.3pt** |
| メモに記載なし (`unanswerable`) | 6 | 記載なし正答率 (`sources=[]`) | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |

#### 比較グラフ（Mermaid / ASCII）

```mermaid
xychart-beta
    title "RAG Evaluation: Before (vector_only) vs After (hybrid) [%]"
    x-axis ["Recall@1", "Recall@3", "MRR@3", "Unanswerable"]
    y-axis "Score (%)" 0 --> 100
    bar [50.0, 72.2, 59.3, 0.0]
    bar [100.0, 100.0, 100.0, 100.0]
```

```text
Recall@1      Before |████████████░░░░░░░░░░░░|  50.0%
              After  |████████████████████████| 100.0%

Recall@3      Before |█████████████████░░░░░░░|  72.2%
              After  |████████████████████████| 100.0%

MRR@3         Before |██████████████░░░░░░░░░░| 0.593
              After  |████████████████████████| 1.000

Unanswerable  Before |░░░░░░░░░░░░░░░░░░░░░░░░|   0.0%
              After  |████████████████████████| 100.0%
```

### なぜ改善したか（課題分析と技術選定の理由）

1. **Before 実測で判明した 2 つの根本課題**
   - **課題① 日本語固有名詞・表記ゆれへの弱さ**: ChromaDB デフォルトの `all-MiniLM-L6-v2` は英語中心モデルのため、日本語の漢字・カタカナ語が細かく分断／未知語化し、「永観堂の夜間拝観ライトアップ（`q06`）」「雨が降ったらどこに行く？（`q07`）」「着物を借りたとき何時までに返せばいい？（`q11`）」などが上位 3 件にすら入りませんでした。
   - **課題② 無関係メモの常時返却とハルシネーション誘発**: 従来実装は関連度しきい値を持たず常に `top_k` 件を返していたため、メモに存在しない質問（大浴場・飛行機・パスポート等）でも無関係メモを 3 件拾って Gemini に渡してしまい、記載なし正答率は **0.0%（0/6）** でした。さらに `all-MiniLM-L6-v2` の日本語ベクトル距離は正解メモと無関係メモの分布が `0.74〜0.99` 付近で大きく重なるため、**距離しきい値だけでは分離できない**ことも実測から分かりました。
2. **AWS Lambda 制約を踏まえた技術選定（外部依存追加なし）**
   - 大規模な多言語モデル（数 GB）や外部形態素解析器（MeCab/Sudachi 等）を追加すると、`Dockerfile.lambda` のイメージサイズ肥大化とコールドスタート悪化を招きます。
   - そこで **Python 標準ライブラリのみ**で、NFKC 正規化・文字種（漢字／カタカナ／英数字／ひらがな）分割・2-gram/3-gram・疑問詞／機能語処理を組み合わせた**軽量日本語 BM25** を実装し、ChromaDB のベクトル順位と **RRF（Reciprocal Rank Fusion）** で融合しました（レイテンシ増加はほぼゼロ、Lambda の読み取り専用環境でもそのまま動作）。
   - さらに **IDF 重み付きクエリ網羅率（coverage）＋ BM25 スコア＋強いベクトル一致のハイブリッド関連度ゲート**を導入し、該当メモが 0 件のときは Gemini を呼ばずに `sources=[]`・`used_gemini=False` で「登録されている旅行メモには、この質問に該当する情報が見つかりませんでした。」と返すことで、**ハルシネーション抑止と無駄な API コスト削減を両立**しました。
   - すべての BM25 統計（DF・平均文書長）と検索対象は `share_id` 単位で厳密に分離しています。

### 評価の再現コマンドと詳細レポート

一時ディレクトリ上の ChromaDB を使うため、実データを汚さず API キー不要で再現できます。

```bash
# オフライン再現（eval/results.json と eval/evaluation_report.md を再生成）
python eval/evaluate_rag.py

# （任意）GEMINI_API_KEY 設定時に実回答のハルシネーション抑止もあわせて検証
python eval/evaluate_rag.py --with-gemini
```

全 24 問の Before / After 詳細ログは [eval/evaluation_report.md](eval/evaluation_report.md) および [eval/results.json](eval/results.json) に保存しています。

### 限界と今後のさらなる改善案

- **語彙が全く重ならない同義語・抽象表現への限界**: 今回の軽量 BM25＋英語中心ベクトルでは、「お土産の本命は阿闍梨餅」のようなメモに対して「お土産の白い恋人はどこで買う？」のようにドメイン名詞（「お土産」）が一致しつつ固有名詞だけ異なる未記載質問で関連メモを拾うケースがあります（この場合は Gemini 側のシステムプロンプトで根拠外を否定して防ぎます）。
- **今後の発展候補**:
  1. **日本語対応・多言語埋め込みモデルへの刷新**: `Gemini Embedding API（gemini-embedding-001）` や量子化済み多言語モデル（`intfloat/multilingual-e5-small` 等）を採用し、Dense Vector 側の日本語意味理解を底上げする。
  2. **Cross-Encoder リランキングの導入**: 一次検索（Hybrid）で絞った上位候補を軽量リランカーで再評価し、部分一致する未記載質問の誤引用をさらに低減する。
  3. **長文メモ向けのチャンク分割＆生成品質評価**: 1 メモが長くなるケースに向けて文単位のオーバーラップ分割を導入し、`--with-gemini` 実行時に RAGAS / LLM-as-a-Judge による Faithfulness（根拠忠実性）評価へ拡張する。

## データ永続化と DB 1 本化（ステップ7：Neon PostgreSQL + `pgvector`）

AWS Lambda の `/tmp` 上で SQLite ＋ ChromaDB に分けて保存していたデータを、**Neon（サーバーレス PostgreSQL + `pgvector`）1 つに統合**できるようになりました。

- **データ永続化**: Lambda のコールドスタートやコンテナ再起動が起きても、しおり・予定・持ち物・自由メモが消えません。
- **DB 1 本化でデータ不整合ゼロ**: `notes` テーブルに `embedding vector(384)` カラムを持たせ、メモの作成・削除と 384 次元ベクトルの保存・削除を **単一 SQL トランザクション（＋ `ON DELETE CASCADE`）** で完結させます（PostgreSQL モードでは ChromaDB へ一切書き込みません）。
- **ハイブリッド検索精度の維持**: `pgvector` のコサイン距離（`<=>`）による Dense 検索順位と、ステップ6の日本語 Sparse BM25 ＋ RRF 融合 ＋ 関連度しきい値ゲート（L2² 距離とコサイン距離の数理換算込み）をそのまま適用します。

### 構成図（本番：AWS Lambda + Neon PostgreSQL + `pgvector`）

```text
ブラウザ
  ↓ HTTPS
AWS Lambda Function URL ＋ Lambda Web Adapter（ポート 8080 へ中継）
  ↓
FastAPI + React（frontend/dist）
  ├── 事前内蔵 ONNX モデル（/opt/chroma_cache: all-MiniLM-L6-v2 / 384次元, 読み取り専用）
  ├── Neon PostgreSQL + pgvector（1つの DB に全データ統合・永続化）
  │     ├── 通常クエリ: DATABASE_URL（Pooled 接続 / -pooler + prepare_threshold=None）
  │     ├── DDL・マイグレーション: DATABASE_URL_UNPOOLED（Direct 接続）
  │     └── テーブル: trips / schedules / packing_items / notes（embedding vector(384)）
  └── Gemini API（GEMINI_API_KEY 設定時のみ・関連メモヒット時のみ呼び出し）
```

### ローカル（SQLite）と本番（Neon）の切替仕様

環境変数 **`DATABASE_URL`** の有無だけで自動的に切り替わります（コード変更不要）。

| 環境変数 `DATABASE_URL` | 動作モード | 構造化データ | ベクトル検索 | 主な用途 |
| --- | --- | --- | --- | --- |
| **未設定（空）** | ローカルモード | SQLite（`SQLITE_DB_PATH`） | ChromaDB（`CHROMA_DB_PATH`） | オフライン開発・ユニットテスト・RAG 評価スクリプト |
| **設定あり** | Neon 本番モード | Neon PostgreSQL | Neon `pgvector`（`notes.embedding`） | AWS Lambda / Render 等の本番永続運用 |

### Pooled 接続 vs Direct 接続の使い分け

Neon では接続 URL が 2 種類発行されます。用途に応じて次のように使い分けます。

1. **`DATABASE_URL`（Pooled 接続 / ホスト名に `-pooler` を含む）**
   - アプリの通常リクエスト（CRUD・RAG 検索）に使用します。PgBouncer 経由で接続を効率よく再利用するため、Lambda のようなサーバーレス環境でも接続数枯渇を防げます。
   - PgBouncer のトランザクションプール環境で起きやすい `prepared statement already exists` エラーを防ぐため、`backend/database.py` では必ず `psycopg.connect(..., prepare_threshold=None)` を指定しています。
2. **`DATABASE_URL_UNPOOLED`（Direct 接続 / `-pooler` なし）**
   - `CREATE EXTENSION IF NOT EXISTS vector;` や `CREATE TABLE` などの **マイグレーション（DDL）** に優先使用します（未指定時は `DATABASE_URL` へフォールバック）。

### マイグレーション手順（冪等・何度実行しても安全）

1. `.env`（またはシェル環境変数）に Neon の `DATABASE_URL_UNPOOLED`（および `DATABASE_URL`）を設定します。
   ※ `.env`・`.env.local`・`.neon` は `.gitignore` と `.dockerignore` で除外済みです。接続 URL やパスワードは絶対に Git にコミットしないでください。
2. 以下のコマンドを実行して `migrations/0001_init_pgvector.sql` を適用します。

```bash
python -m backend.migrate
```

3. アプリ起動時（`database.init_db()`）は、既にテーブルが存在していれば軽量チェック（`to_regclass`）だけで即座にスキップするため、Lambda のコールドスタート負荷を最小限に抑えます。未作成時のみ自動でマイグレーションを適用します。

## 開発ステップ

1. **プロジェクト雛形作成**（✅ 完了）: リポジトリ構成・要件・README を整備
2. **バックエンド API**（✅ 完了）: FastAPI で SQLite（予定・持ち物）および ChromaDB + Gemini（自由メモの登録・RAG 検索）を実装
3. **最小フロントエンド**（✅ 完了）: React + TypeScript（Vite）で旅程・持ち物の管理と RAG 検索 UI を作成し、FastAPI から `frontend/dist` を配信
4. **Docker 化と早期デプロイ準備**（✅ 完了）: マルチステージ `Dockerfile`、`Dockerfile.lambda`、`docker-compose.yml`、`render.yaml`、`/api/health` を整備
5. **URL 共有と安全対策**（✅ 完了）: 128 bit 共有 ID、検索エンジン除外、レート制限、入力／件数／ボディサイズ制限、RAG プロンプトインジェクション対策、CORS 引き締め、セキュリティヘッダーを実装
6. **精度検証と改善**（✅ 完了）: 日本語ベンチマーク（18 メモ・24 問・4 カテゴリ）を作成し、Before（`vector_only`）の課題を実測特定したうえで、ハイブリッド検索（Dense Vector + 日本語 BM25 + RRF）＋関連度しきい値によるハルシネーション抑止を実装・再実測・レポート化
7. **データ永続化と DB 1 本化（Neon PostgreSQL + `pgvector`）**（✅ 完了）: `migrations/0001_init_pgvector.sql` と `backend/migrate.py` を整備し、`DATABASE_URL` 設定時は Neon PostgreSQL + `pgvector` 1 本化（Pooled 接続＋`prepare_threshold=None`、Direct 接続マイグレーション、単一トランザクションでのメモ＆384次元ベクトル保存・削除）、未設定時はローカル SQLite + ChromaDB へ自動フォールバックする構成を実装・検証
