"""旅行のしおり＋RAGアプリ FastAPI バックエンド本体。"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend import database, rag, security
from backend.schemas import (
    HealthResponse,
    MessageResponse,
    NoteCreate,
    NoteResponse,
    PackingItemCreate,
    PackingItemResponse,
    PackingItemUpdate,
    RagSearchRequest,
    RagSearchResponse,
    ScheduleCreate,
    ScheduleResponse,
    TripCreate,
    TripDetailResponse,
    TripResponse,
)

logger = logging.getLogger(__name__)

# バリデーションエラー（422）を日本語で分かりやすく返すための項目名マップ
_FIELD_LABELS: dict[str, str] = {
    "title": "タイトル",
    "description": "説明",
    "day_label": "日程・ラベル",
    "start_time": "時間",
    "location": "場所",
    "memo": "メモ",
    "name": "持ち物名",
    "content": "メモ内容",
    "query": "質問内容",
    "top_k": "検索件数（top_k）",
    "is_checked": "チェック状態",
}


def _format_validation_error_ja(error: dict) -> str:
    """Pydantic / FastAPI のバリデーションエラー1件を分かりやすい日本語に変換する。"""
    loc = error.get("loc", ())
    field_key = str(loc[-1]) if loc else ""
    label = _FIELD_LABELS.get(field_key, field_key or "入力項目")
    err_type = str(error.get("type", ""))
    ctx = error.get("ctx") or {}

    if err_type == "string_too_short":
        return f"{label}を入力してください。"
    if err_type == "string_too_long":
        max_len = ctx.get("max_length")
        if max_len is not None:
            return f"{label}は {max_len} 文字以内で入力してください。"
        return f"{label}の文字数が上限を超えています。"
    if err_type == "missing":
        return f"{label}は必須項目です。"
    if err_type == "less_than_equal":
        le_val = ctx.get("le")
        return f"{label}は {le_val} 以下で指定してください。"
    if err_type == "greater_than_equal":
        ge_val = ctx.get("ge")
        return f"{label}は {ge_val} 以上で指定してください。"
    if err_type in {"int_parsing", "bool_parsing", "string_type"}:
        return f"{label}の入力形式が正しくありません。"
    return f"{label}の入力内容を確認してください。"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """アプリ起動時に DB スキーマと埋め込みモデル参照先を初期化する。"""
    database.init_db()
    if database.is_postgres_enabled():
        rag.configure_chroma_onnx_cache()
    else:
        rag.ensure_chroma_db_dir()
    yield


app = FastAPI(
    title="旅行のしおり＋RAG API",
    description="予定・持ち物管理と自由メモのハイブリッド RAG 検索（Neon PostgreSQL + pgvector / ローカル SQLite + ChromaDB + Gemini）を提供するバックエンド API です。",
    version="0.1.0",
    lifespan=lifespan,
)

# ミドルウェアは後から追加したものほど外側で実行される。
# リクエストの流れ: SecurityHeaders → CORS → RequestBodySizeLimit → ルートハンドラ
# これにより 413 / 429 などのエラー応答にも確実にセキュリティヘッダーと CORS が付与される。
app.add_middleware(security.RequestBodySizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=security.parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)
app.add_middleware(security.SecurityHeadersMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """文字数超過や空文字などの 422 エラーを日本語メッセージで返す。"""
    messages = [_format_validation_error_ja(err) for err in exc.errors()]
    detail = " / ".join(dict.fromkeys(messages)) if messages else "入力内容を確認してください。"
    return JSONResponse(
        status_code=422,
        content={"detail": detail},
    )


# Vite でビルドしたフロントエンド成果物（frontend/dist）のパス
DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def get_frontend_dist_dir() -> Path:
    """ビルド済みフロントエンド（frontend/dist）のディレクトリを返す。"""
    env_dir = os.getenv("FRONTEND_DIST_DIR")
    return Path(env_dir) if env_dir else DEFAULT_FRONTEND_DIST_DIR


def _serve_spa_index() -> FileResponse:
    """ビルド済み frontend/dist/index.html を返す。未ビルド時は 404 を返す。"""
    index_html = get_frontend_dist_dir() / "index.html"
    if not index_html.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "フロントエンドが未ビルドです。"
                "frontend/ で `npm run build` を実行するか、"
                "開発時は Vite 開発サーバー（http://localhost:5173）を利用してください。"
            ),
        )
    return FileResponse(index_html)


def _validate_share_id_or_400(share_id: str) -> None:
    """share_id の形式（文字種・長さ）を検証し、不正なら 400 を返す。"""
    if not security.is_valid_share_id(share_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="共有 ID の形式が正しくありません。",
        )


def _get_trip_or_404(share_id: str) -> dict:
    """share_id の形式検証後にしおりを取得し、存在しなければ 404 を返す。"""
    _validate_share_id_or_400(share_id)
    trip = database.get_trip_by_share_id(share_id)
    if trip is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定されたしおりが見つかりません。",
        )
    return trip


def _generate_unique_share_id() -> str:
    """推測しにくく重複しない 128 bit（22 文字）の share_id を発行する。"""
    for _ in range(10):
        share_id = database.generate_share_id()
        if database.get_trip_by_share_id(share_id) is None:
            return share_id
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="共有 ID の生成に失敗しました。もう一度お試しください。",
    )


def _enforce_write_rate_limit(request: Request) -> None:
    """書き込み系 API のレート制限を適用する（超過時は HTTP 429 + Retry-After）。"""
    client_ip = security.get_client_ip(request)
    allowed, retry_after, detail = security.check_write_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )


def _enforce_rag_rate_limit(request: Request) -> None:
    """RAG 検索 API のレート制限（IP 上限＋全体上限）を適用する。"""
    client_ip = security.get_client_ip(request)
    allowed, retry_after, detail = security.check_rag_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )


# --- フロントエンド配信（frontend/dist ビルド済み時） ---


@app.get("/assets/{asset_path:path}", include_in_schema=False)
def serve_frontend_asset(asset_path: str) -> FileResponse:
    """Vite ビルド後の静的アセット（JS / CSS など）を安全に配信する。"""
    assets_dir = (get_frontend_dist_dir() / "assets").resolve()
    target = (assets_dir / asset_path).resolve()
    try:
        target.relative_to(assets_dir)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定されたアセットが見つかりません。",
        ) from exc

    if not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定されたアセットが見つかりません。",
        )
    return FileResponse(target)


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """トップページの HTML を返す。"""
    return _serve_spa_index()


@app.get("/trips/{share_id}", include_in_schema=False)
def serve_trip_page(share_id: str) -> FileResponse:
    """しおりページの HTML を返す（実際の画面描画は React が行う）。"""
    _validate_share_id_or_400(share_id)
    return _serve_spa_index()


# --- ヘルスチェック ---


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """サーバー稼働確認用のヘルスチェック。"""
    return HealthResponse(status="ok")


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def api_health_check() -> HealthResponse:
    """クラウドのヘルスチェック（Render 等）向けの稼働確認エンドポイント。"""
    return HealthResponse(status="ok")


# --- しおり (Trips) ---


@app.post(
    "/api/trips",
    response_model=TripResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Trips"],
)
def create_trip(payload: TripCreate) -> TripResponse:
    """新しいしおりを作成し、共有用の share_id を発行する。"""
    share_id = _generate_unique_share_id()
    trip = database.create_trip(
        share_id=share_id,
        title=payload.title,
        description=payload.description,
    )
    return TripResponse(**trip)


@app.get(
    "/api/trips/{share_id}",
    response_model=TripDetailResponse,
    tags=["Trips"],
)
def get_trip(share_id: str) -> TripDetailResponse:
    """しおりの基本情報と、予定・持ち物・自由メモの一覧をまとめて取得する。"""
    trip = _get_trip_or_404(share_id)
    trip_id = trip["id"]
    return TripDetailResponse(
        **trip,
        schedules=[ScheduleResponse(**s) for s in database.list_schedules(trip_id)],
        packing_items=[PackingItemResponse(**p) for p in database.list_packing_items(trip_id)],
        notes=[NoteResponse(**n) for n in database.list_notes(trip_id)],
    )


# --- 予定 (Schedules) ---


@app.post(
    "/api/trips/{share_id}/schedules",
    response_model=ScheduleResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Schedules"],
)
def create_schedule(share_id: str, payload: ScheduleCreate) -> ScheduleResponse:
    """しおりに予定を1件追加する。"""
    trip = _get_trip_or_404(share_id)
    try:
        schedule = database.create_schedule(
            trip_id=trip["id"],
            title=payload.title,
            day_label=payload.day_label,
            start_time=payload.start_time,
            location=payload.location,
            memo=payload.memo,
        )
    except database.TripItemLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return ScheduleResponse(**schedule)


@app.delete(
    "/api/trips/{share_id}/schedules/{schedule_id}",
    response_model=MessageResponse,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Schedules"],
)
def delete_schedule(share_id: str, schedule_id: int) -> MessageResponse:
    """しおりから指定した予定を削除する。"""
    trip = _get_trip_or_404(share_id)
    deleted = database.delete_schedule(trip_id=trip["id"], schedule_id=schedule_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定された予定が見つかりません。",
        )
    return MessageResponse(message="予定を削除しました。")


# --- 持ち物 (Packing Items) ---


@app.post(
    "/api/trips/{share_id}/packing-items",
    response_model=PackingItemResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Packing Items"],
)
def create_packing_item(share_id: str, payload: PackingItemCreate) -> PackingItemResponse:
    """しおりに持ち物を1件追加する。"""
    trip = _get_trip_or_404(share_id)
    try:
        item = database.create_packing_item(trip_id=trip["id"], name=payload.name)
    except database.TripItemLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return PackingItemResponse(**item)


@app.patch(
    "/api/trips/{share_id}/packing-items/{item_id}",
    response_model=PackingItemResponse,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Packing Items"],
)
def update_packing_item(
    share_id: str,
    item_id: int,
    payload: PackingItemUpdate,
) -> PackingItemResponse:
    """持ち物のチェック状態（準備済み／未準備）を更新する。"""
    trip = _get_trip_or_404(share_id)
    item = database.update_packing_item(
        trip_id=trip["id"],
        item_id=item_id,
        is_checked=payload.is_checked,
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定された持ち物が見つかりません。",
        )
    return PackingItemResponse(**item)


@app.delete(
    "/api/trips/{share_id}/packing-items/{item_id}",
    response_model=MessageResponse,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Packing Items"],
)
def delete_packing_item(share_id: str, item_id: int) -> MessageResponse:
    """しおりから指定した持ち物を削除する。"""
    trip = _get_trip_or_404(share_id)
    deleted = database.delete_packing_item(trip_id=trip["id"], item_id=item_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定された持ち物が見つかりません。",
        )
    return MessageResponse(message="持ち物を削除しました。")


# --- 自由メモ (Notes) ---


@app.post(
    "/api/trips/{share_id}/notes",
    response_model=NoteResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Notes"],
)
def create_note(share_id: str, payload: NoteCreate) -> NoteResponse:
    """自由メモを追加する。

    - PostgreSQL + pgvector モード: 先に 384 次元ベクトルを計算し、単一 SQL トランザクションで
      notes.content と notes.embedding を同時に保存する（ChromaDB は使用しない）。
    - ローカル SQLite モード: SQLite と ChromaDB の両方へ保存する。
    """
    trip = _get_trip_or_404(share_id)
    if database.is_postgres_enabled():
        if database.count_notes(trip["id"]) >= database.MAX_NOTES_PER_TRIP:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"1つのしおりに登録できる自由メモは最大 {database.MAX_NOTES_PER_TRIP} 件までです。",
            )
        try:
            embedding = rag.embed_text(payload.content)
        except Exception as exc:
            logger.exception("自由メモの埋め込みベクトル生成に失敗しました")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="自由メモのベクトル登録に失敗しました。時間をおいて再度お試しください。",
            ) from exc
        try:
            note = database.create_note(
                trip_id=trip["id"],
                content=payload.content,
                embedding=embedding,
            )
        except database.TripItemLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return NoteResponse(**note)

    try:
        note = database.create_note(trip_id=trip["id"], content=payload.content)
    except database.TripItemLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    try:
        rag.add_note_to_vector_store(
            share_id=share_id,
            note_id=note["id"],
            content=note["content"],
        )
    except Exception as exc:
        # ChromaDB への保存に失敗した場合は SQLite 側も取り消して整合性を保つ
        database.delete_note(trip_id=trip["id"], note_id=note["id"])
        logger.exception("自由メモのベクトル登録に失敗しました")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="自由メモのベクトル登録に失敗しました。時間をおいて再度お試しください。",
        ) from exc
    return NoteResponse(**note)


@app.delete(
    "/api/trips/{share_id}/notes/{note_id}",
    response_model=MessageResponse,
    dependencies=[Depends(_enforce_write_rate_limit)],
    tags=["Notes"],
)
def delete_note(share_id: str, note_id: int) -> MessageResponse:
    """自由メモを削除する（PostgreSQL モードでは単一 DELETE で本文・ベクトルを同時削除）。"""
    trip = _get_trip_or_404(share_id)
    deleted = database.delete_note(trip_id=trip["id"], note_id=note_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定された自由メモが見つかりません。",
        )
    if not database.is_postgres_enabled():
        rag.delete_note_from_vector_store(note_id=note_id)
    return MessageResponse(message="自由メモを削除しました。")


# --- RAG 検索 ---


@app.post(
    "/api/trips/{share_id}/rag/search",
    response_model=RagSearchResponse,
    dependencies=[Depends(_enforce_rag_rate_limit)],
    tags=["RAG"],
)
def rag_search(share_id: str, payload: RagSearchRequest) -> RagSearchResponse:
    """指定したしおりの自由メモだけを対象に RAG 検索を行う。"""
    trip = _get_trip_or_404(share_id)
    result = rag.search_notes_with_rag(
        share_id=share_id,
        query=payload.query,
        top_k=payload.top_k,
        trip_id=trip["id"],
    )
    return RagSearchResponse(**result)
