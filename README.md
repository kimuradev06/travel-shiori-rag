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
│   ├── database.py       # SQLite 接続・初期化・CRUD
│   ├── rag.py            # ChromaDB + Gemini による自由メモの RAG 検索
│   ├── schemas.py        # リクエスト／レスポンスの型定義
│   └── requirements.txt  # Python 依存ライブラリ
├── frontend/             # React + TypeScript（Vite）フロントエンド
├── tests/                # バックエンド自動テスト
├── Dockerfile            # マルチステージビルド（Node でビルド → Python で実行）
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

## 開発ステップ

1. **プロジェクト雛形作成**（完了）: リポジトリ構成・要件・README を整備
2. **バックエンド API**（完了）: FastAPI で SQLite（予定・持ち物）および ChromaDB + Gemini（自由メモの登録・RAG 検索）を実装
3. **最小フロントエンド**（完了）: React + TypeScript（Vite）で旅程・持ち物の管理と RAG 検索 UI を作成し、FastAPI から `frontend/dist` を配信
4. **Docker 化と早期デプロイ準備**（完了）: マルチステージ `Dockerfile`、`docker-compose.yml`、`render.yaml`、`/api/health` を整備
5. **URL 共有と安全対策**（今後）: 入力バリデーション強化、API キー保護、レート制限などの安全対策を整える
6. **精度検証**（今後）: 旅行メモのテストデータを用いて RAG の検索精度・回答品質（ハルシネーション抑制やチャンク設計など）を検証・改善する
