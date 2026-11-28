"""旅行のしおり＋RAGアプリ FastAPI バックエンド本体。"""

from __future__ import annotations

from contextlib import asynccontextmanager
import secrets

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from backend import database, rag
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """アプリ起動時に SQLite テーブルを初期化する。"""
    database.init_db()
    yield


app = FastAPI(
    title="旅行のしおり＋RAG API",
    description="予定・持ち物管理（SQLite）と自由メモの RAG 検索（ChromaDB + Gemini）を提供するバックエンド API です。",
    version="0.1.0",
    lifespan=lifespan,
)

# ステップ3のフロントエンド連携を見据えて CORS を許可しておく
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_trip_or_404(share_id: str) -> dict:
    """share_id に一致するしおりを取得し、存在しなければ 404 を返す。"""
    trip = database.get_trip_by_share_id(share_id)
    if trip is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定されたしおりが見つかりません。",
        )
    return trip


def _generate_unique_share_id() -> str:
    """推測しにくく重複しない share_id を発行する。"""
    for _ in range(10):
        share_id = secrets.token_urlsafe(8)
        if database.get_trip_by_share_id(share_id) is None:
            return share_id
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="共有 ID の生成に失敗しました。もう一度お試しください。",
    )


# --- ヘルスチェック ---


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """サーバー稼働確認用のヘルスチェック。"""
    return HealthResponse(status="ok")


# --- しおり (Trips) ---


@app.post(
    "/api/trips",
    response_model=TripResponse,
    status_code=status.HTTP_201_CREATED,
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
    tags=["Schedules"],
)
def create_schedule(share_id: str, payload: ScheduleCreate) -> ScheduleResponse:
    """しおりに予定を1件追加する。"""
    trip = _get_trip_or_404(share_id)
    schedule = database.create_schedule(
        trip_id=trip["id"],
        title=payload.title,
        day_label=payload.day_label,
        start_time=payload.start_time,
        location=payload.location,
        memo=payload.memo,
    )
    return ScheduleResponse(**schedule)


@app.delete(
    "/api/trips/{share_id}/schedules/{schedule_id}",
    response_model=MessageResponse,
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
    tags=["Packing Items"],
)
def create_packing_item(share_id: str, payload: PackingItemCreate) -> PackingItemResponse:
    """しおりに持ち物を1件追加する。"""
    trip = _get_trip_or_404(share_id)
    item = database.create_packing_item(trip_id=trip["id"], name=payload.name)
    return PackingItemResponse(**item)


@app.patch(
    "/api/trips/{share_id}/packing-items/{item_id}",
    response_model=PackingItemResponse,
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
    tags=["Notes"],
)
def create_note(share_id: str, payload: NoteCreate) -> NoteResponse:
    """自由メモを追加し、SQLite と ChromaDB の両方に保存する。"""
    trip = _get_trip_or_404(share_id)
    note = database.create_note(trip_id=trip["id"], content=payload.content)
    try:
        rag.add_note_to_vector_store(
            share_id=share_id,
            note_id=note["id"],
            content=note["content"],
        )
    except Exception as exc:
        # ChromaDB への保存に失敗した場合は SQLite 側も取り消して整合性を保つ
        database.delete_note(trip_id=trip["id"], note_id=note["id"])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"自由メモのベクトル登録に失敗しました: {exc}",
        ) from exc
    return NoteResponse(**note)


@app.delete(
    "/api/trips/{share_id}/notes/{note_id}",
    response_model=MessageResponse,
    tags=["Notes"],
)
def delete_note(share_id: str, note_id: int) -> MessageResponse:
    """自由メモを SQLite と ChromaDB の両方から削除する。"""
    trip = _get_trip_or_404(share_id)
    deleted = database.delete_note(trip_id=trip["id"], note_id=note_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="指定された自由メモが見つかりません。",
        )
    rag.delete_note_from_vector_store(note_id=note_id)
    return MessageResponse(message="自由メモを削除しました。")


# --- RAG 検索 ---


@app.post(
    "/api/trips/{share_id}/rag/search",
    response_model=RagSearchResponse,
    tags=["RAG"],
)
def rag_search(share_id: str, payload: RagSearchRequest) -> RagSearchResponse:
    """指定したしおりの自由メモだけを対象に RAG 検索を行う。"""
    _get_trip_or_404(share_id)
    result = rag.search_notes_with_rag(
        share_id=share_id,
        query=payload.query,
        top_k=payload.top_k,
    )
    return RagSearchResponse(**result)
