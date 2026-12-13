"""API のリクエスト・レスポンスの型定義（Pydantic スキーマ）。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# --- 入力文字数・数値の上限（DoS・コスト増防止のためフロントエンドと揃える） ---

MAX_TRIP_TITLE_LENGTH = 100
MAX_TRIP_DESCRIPTION_LENGTH = 500

MAX_SCHEDULE_DAY_LABEL_LENGTH = 30
MAX_SCHEDULE_START_TIME_LENGTH = 20
MAX_SCHEDULE_TITLE_LENGTH = 120
MAX_SCHEDULE_LOCATION_LENGTH = 150
MAX_SCHEDULE_MEMO_LENGTH = 500

MAX_PACKING_ITEM_NAME_LENGTH = 100
MAX_NOTE_CONTENT_LENGTH = 1000

MAX_RAG_QUERY_LENGTH = 300
MIN_RAG_TOP_K = 1
MAX_RAG_TOP_K = 5


class _InputModel(BaseModel):
    """リクエスト入力の共通設定（前後の空白を自動除去し、空白のみの入力を拒否する）。"""

    model_config = ConfigDict(str_strip_whitespace=True)


# --- 共通 ---


class HealthResponse(BaseModel):
    """ヘルスチェックのレスポンス。"""

    status: str


class MessageResponse(BaseModel):
    """削除完了などのシンプルなメッセージレスポンス。"""

    message: str


# --- 予定 (schedules) ---


class ScheduleCreate(_InputModel):
    """予定を追加するときのリクエスト。"""

    day_label: str = Field(
        default="",
        max_length=MAX_SCHEDULE_DAY_LABEL_LENGTH,
        examples=["1日目"],
    )
    start_time: str = Field(
        default="",
        max_length=MAX_SCHEDULE_START_TIME_LENGTH,
        examples=["10:00"],
    )
    title: str = Field(
        ...,
        min_length=1,
        max_length=MAX_SCHEDULE_TITLE_LENGTH,
        examples=["京都駅に集合"],
    )
    location: str = Field(
        default="",
        max_length=MAX_SCHEDULE_LOCATION_LENGTH,
        examples=["京都駅 中央改札"],
    )
    memo: str = Field(
        default="",
        max_length=MAX_SCHEDULE_MEMO_LENGTH,
        examples=["新幹線はのぞみ15号"],
    )


class ScheduleResponse(BaseModel):
    """予定のレスポンス。"""

    id: int
    trip_id: int
    day_label: str
    start_time: str
    title: str
    location: str
    memo: str
    created_at: str


# --- 持ち物 (packing_items) ---


class PackingItemCreate(_InputModel):
    """持ち物を追加するときのリクエスト。"""

    name: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PACKING_ITEM_NAME_LENGTH,
        examples=["モバイルバッテリー"],
    )


class PackingItemUpdate(BaseModel):
    """持ち物のチェック状態を更新するときのリクエスト。"""

    is_checked: bool


class PackingItemResponse(BaseModel):
    """持ち物のレスポンス。"""

    id: int
    trip_id: int
    name: str
    is_checked: bool
    created_at: str


# --- 自由メモ (notes) ---


class NoteCreate(_InputModel):
    """自由メモを追加するときのリクエスト。"""

    content: str = Field(
        ...,
        min_length=1,
        max_length=MAX_NOTE_CONTENT_LENGTH,
        examples=["雨の日は京都鉄道博物館に行くのが良さそう。抹茶カフェは鴨川沿いにある。"],
    )


class NoteResponse(BaseModel):
    """自由メモのレスポンス。"""

    id: int
    trip_id: int
    content: str
    created_at: str


# --- しおり (trips) ---


class TripCreate(_InputModel):
    """しおりを新規作成するときのリクエスト。"""

    title: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TRIP_TITLE_LENGTH,
        examples=["京都2泊3日旅行"],
    )
    description: str = Field(
        default="",
        max_length=MAX_TRIP_DESCRIPTION_LENGTH,
        examples=["秋の紅葉シーズンに友達と行く京都旅"],
    )


class TripResponse(BaseModel):
    """しおり作成時のレスポンス。"""

    id: int
    share_id: str
    title: str
    description: str
    created_at: str


class TripDetailResponse(TripResponse):
    """しおり詳細（予定・持ち物・自由メモ一覧付き）のレスポンス。"""

    schedules: list[ScheduleResponse]
    packing_items: list[PackingItemResponse]
    notes: list[NoteResponse]


# --- RAG 検索 ---


class RagSearchRequest(_InputModel):
    """RAG 検索のリクエスト。"""

    query: str = Field(
        ...,
        min_length=1,
        max_length=MAX_RAG_QUERY_LENGTH,
        examples=["雨の日の代替案あった？"],
    )
    top_k: int = Field(default=MAX_RAG_TOP_K, ge=MIN_RAG_TOP_K, le=MAX_RAG_TOP_K)


class RagSourceNote(BaseModel):
    """RAG 検索で参照された自由メモ。"""

    note_id: int
    content: str
    distance: float | None = None


class RagSearchResponse(BaseModel):
    """RAG 検索のレスポンス。"""

    query: str
    answer: str
    sources: list[RagSourceNote]
    used_gemini: bool
