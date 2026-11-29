/** FastAPI バックエンド（backend/schemas.py）に対応する型定義 */

export interface Trip {
  id: number;
  share_id: string;
  title: string;
  description: string;
  created_at: string;
}

export interface Schedule {
  id: number;
  trip_id: number;
  day_label: string;
  start_time: string;
  title: string;
  location: string;
  memo: string;
  created_at: string;
}

export interface ScheduleCreateInput {
  day_label: string;
  start_time: string;
  title: string;
  location: string;
  memo: string;
}

export interface PackingItem {
  id: number;
  trip_id: number;
  name: string;
  is_checked: boolean;
  created_at: string;
}

export interface Note {
  id: number;
  trip_id: number;
  content: string;
  created_at: string;
}

export interface TripDetail extends Trip {
  schedules: Schedule[];
  packing_items: PackingItem[];
  notes: Note[];
}

export interface RagSourceNote {
  note_id: number;
  content: string;
  distance: number | null;
}

export interface RagSearchResponse {
  query: string;
  answer: string;
  sources: RagSourceNote[];
  used_gemini: boolean;
}

export interface MessageResponse {
  message: string;
}
