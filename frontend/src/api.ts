/** FastAPI バックエンド API を呼び出すためのクライアント関数群 */

import type {
  MessageResponse,
  Note,
  PackingItem,
  RagSearchResponse,
  Schedule,
  ScheduleCreateInput,
  Trip,
  TripDetail,
} from "./types";

export class ApiError extends Error {
  status: number;
  retryAfterSeconds?: number;

  constructor(message: string, status: number, retryAfterSeconds?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

interface ValidationErrorItem {
  msg?: string;
}

interface ErrorResponseBody {
  detail?: string | ValidationErrorItem[];
}

async function apiRequest<T>(
  path: string,
  options: { method?: string; body?: unknown } = {}
): Promise<T> {
  const headers: Record<string, string> = {};
  const init: RequestInit = {
    method: options.method ?? "GET",
    headers,
  };

  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(
      "サーバーに接続できませんでした。FastAPI の起動状態を確認してください。",
      0
    );
  }

  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const errorBody = (data ?? {}) as ErrorResponseBody;
    const retryAfterHeader = response.headers.get("Retry-After");
    const parsedRetryAfter = retryAfterHeader
      ? Number.parseInt(retryAfterHeader, 10)
      : Number.NaN;
    const retryAfterSeconds =
      Number.isFinite(parsedRetryAfter) && parsedRetryAfter > 0
        ? parsedRetryAfter
        : undefined;

    let message = `リクエストに失敗しました（ステータス: ${response.status}）`;

    if (typeof errorBody.detail === "string" && errorBody.detail.trim()) {
      message = errorBody.detail;
    } else if (Array.isArray(errorBody.detail) && errorBody.detail.length > 0) {
      message = errorBody.detail
        .map((item) => item.msg ?? "入力内容を確認してください。")
        .join(" / ");
    } else if (response.status === 429) {
      message = retryAfterSeconds
        ? `短時間にリクエストが集中しました。約 ${retryAfterSeconds} 秒後にもう一度お試しください。`
        : "短時間にリクエストが集中しました。少し時間を置いてからもう一度お試しください。";
    } else if (response.status === 413) {
      message = "送信データが大きすぎます。入力内容を短くしてお試しください。";
    } else if (response.status === 400 || response.status === 422) {
      message = "入力内容を確認してください。";
    }

    throw new ApiError(message, response.status, retryAfterSeconds);
  }

  return data as T;
}

// --- URL・share_id のユーティリティ ---

export function getShareIdFromPathname(pathname: string): string | null {
  const match = pathname.match(/^\/trips\/([^/]+)\/?$/);
  if (!match) {
    return null;
  }
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return match[1];
  }
}

export function extractShareId(rawInput: string): string {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    return "";
  }

  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const parsed = new URL(trimmed);
      return getShareIdFromPathname(parsed.pathname) ?? "";
    } catch {
      return "";
    }
  }

  const pathMatch = trimmed.match(/^\/?trips\/([^/?#]+)\/?$/);
  if (pathMatch) {
    try {
      return decodeURIComponent(pathMatch[1]);
    } catch {
      return pathMatch[1];
    }
  }

  if (!trimmed.includes("/")) {
    return trimmed;
  }

  return "";
}

export function sortSchedules(schedules: Schedule[]): Schedule[] {
  return [...schedules].sort((a, b) => {
    if (a.day_label !== b.day_label) {
      return a.day_label < b.day_label ? -1 : 1;
    }
    if (a.start_time !== b.start_time) {
      return a.start_time < b.start_time ? -1 : 1;
    }
    return a.id - b.id;
  });
}

// --- しおり (Trips) ---

export function createTrip(title: string, description: string): Promise<Trip> {
  return apiRequest<Trip>("/api/trips", {
    method: "POST",
    body: { title, description },
  });
}

export function fetchTripDetail(shareId: string): Promise<TripDetail> {
  return apiRequest<TripDetail>(`/api/trips/${encodeURIComponent(shareId)}`);
}

// --- 予定 (Schedules) ---

export function createSchedule(
  shareId: string,
  payload: ScheduleCreateInput
): Promise<Schedule> {
  return apiRequest<Schedule>(
    `/api/trips/${encodeURIComponent(shareId)}/schedules`,
    { method: "POST", body: payload }
  );
}

export function deleteSchedule(
  shareId: string,
  scheduleId: number
): Promise<MessageResponse> {
  return apiRequest<MessageResponse>(
    `/api/trips/${encodeURIComponent(shareId)}/schedules/${scheduleId}`,
    { method: "DELETE" }
  );
}

// --- 持ち物 (Packing Items) ---

export function createPackingItem(
  shareId: string,
  name: string
): Promise<PackingItem> {
  return apiRequest<PackingItem>(
    `/api/trips/${encodeURIComponent(shareId)}/packing-items`,
    { method: "POST", body: { name } }
  );
}

export function updatePackingItem(
  shareId: string,
  itemId: number,
  isChecked: boolean
): Promise<PackingItem> {
  return apiRequest<PackingItem>(
    `/api/trips/${encodeURIComponent(shareId)}/packing-items/${itemId}`,
    { method: "PATCH", body: { is_checked: isChecked } }
  );
}

export function deletePackingItem(
  shareId: string,
  itemId: number
): Promise<MessageResponse> {
  return apiRequest<MessageResponse>(
    `/api/trips/${encodeURIComponent(shareId)}/packing-items/${itemId}`,
    { method: "DELETE" }
  );
}

// --- 自由メモ (Notes) ---

export function createNote(shareId: string, content: string): Promise<Note> {
  return apiRequest<Note>(
    `/api/trips/${encodeURIComponent(shareId)}/notes`,
    { method: "POST", body: { content } }
  );
}

export function deleteNote(
  shareId: string,
  noteId: number
): Promise<MessageResponse> {
  return apiRequest<MessageResponse>(
    `/api/trips/${encodeURIComponent(shareId)}/notes/${noteId}`,
    { method: "DELETE" }
  );
}

// --- RAG 検索 ---

export function searchNotesWithRag(
  shareId: string,
  query: string,
  topK = 5
): Promise<RagSearchResponse> {
  return apiRequest<RagSearchResponse>(
    `/api/trips/${encodeURIComponent(shareId)}/rag/search`,
    { method: "POST", body: { query, top_k: topK } }
  );
}
