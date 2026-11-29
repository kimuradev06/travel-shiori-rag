import { useEffect, useState, type MouseEvent } from "react";
import { ApiError, fetchTripDetail } from "../api";
import type { TripDetail } from "../types";
import { NoteSection } from "./NoteSection";
import { PackingSection } from "./PackingSection";
import { RagSection } from "./RagSection";
import { ScheduleSection } from "./ScheduleSection";

interface TripViewProps {
  shareId: string;
  onBackToTop: () => void;
}

/**
 * しおり詳細画面（`/trips/{share_id}`）。
 * タイトル・説明・共有 URL コピーと、予定・持ち物・自由メモ・RAG 検索の4セクションを表示します。
 */
export function TripView({ shareId, onBackToTop }: TripViewProps) {
  const [trip, setTrip] = useState<TripDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorTitle, setErrorTitle] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [copyFeedback, setCopyFeedback] = useState("");

  useEffect(() => {
    let cancelled = false;

    const load = async () => {
      setLoading(true);
      setTrip(null);
      setErrorTitle("");
      setErrorMessage("");
      setCopyFeedback("");

      try {
        const data = await fetchTripDetail(shareId);
        if (cancelled) {
          return;
        }
        setTrip(data);
        document.title = `${data.title} | 旅行のしおり＋RAG`;
      } catch (err) {
        if (cancelled) {
          return;
        }
        if (err instanceof ApiError && err.status === 404) {
          setErrorTitle("指定されたしおりが見つかりませんでした");
          setErrorMessage(
            "共有 ID または URL に誤りがあるか、存在しないしおりです。トップ画面から新しく作成するか、正しい URL をご確認ください。"
          );
        } else {
          setErrorTitle("しおりの読み込みに失敗しました");
          setErrorMessage(
            err instanceof Error ? err.message : "不明なエラーが発生しました。"
          );
        }
        document.title = "エラー | 旅行のしおり＋RAG";
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, [shareId]);

  const handleBackLinkClick = (event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    onBackToTop();
  };

  if (loading) {
    return (
      <section className="card state-card" role="status">
        <div className="spinner" aria-hidden="true" />
        <p>しおりを読み込んでいます...</p>
      </section>
    );
  }

  if (errorTitle || !trip) {
    return (
      <section className="card state-card">
        <h2>{errorTitle || "しおりが見つかりませんでした"}</h2>
        <p className="error-view-message">{errorMessage}</p>
        <button type="button" className="btn btn-primary" onClick={onBackToTop}>
          トップへ戻る
        </button>
      </section>
    );
  }

  const shareUrl = `${window.location.origin}/trips/${encodeURIComponent(trip.share_id)}`;

  const handleCopyShareUrl = async () => {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(shareUrl);
      } else {
        const tempInput = document.createElement("input");
        tempInput.value = shareUrl;
        document.body.appendChild(tempInput);
        tempInput.select();
        document.execCommand("copy");
        document.body.removeChild(tempInput);
      }
      setCopyFeedback("共有 URL をコピーしました！");
    } catch {
      setCopyFeedback("コピーに失敗しました。URL 欄から手動でコピーしてください。");
    }

    window.setTimeout(() => {
      setCopyFeedback("");
    }, 2500);
  };

  return (
    <section>
      <section className="card trip-header-card">
        <div className="trip-header-top">
          <a href="/" className="back-link" onClick={handleBackLinkClick}>
            &larr; トップへ戻る
          </a>
          <span className="share-id-badge">ID: {trip.share_id}</span>
        </div>

        <h1 className="trip-title">{trip.title}</h1>
        {trip.description && (
          <p className="trip-description">{trip.description}</p>
        )}

        <div className="share-box">
          <label htmlFor="share-url-input" className="share-label">
            共有 URL（この URL を同行者に送ってください）
          </label>
          <div className="share-url-row">
            <input
              id="share-url-input"
              type="text"
              className="share-url-input"
              readOnly
              value={shareUrl}
            />
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleCopyShareUrl}
            >
              URL をコピー
            </button>
          </div>
          <p className="copy-feedback" aria-live="polite">
            {copyFeedback}
          </p>
        </div>
      </section>

      <div className="trip-sections">
        <ScheduleSection
          shareId={trip.share_id}
          schedules={trip.schedules}
          onChange={(nextSchedules) =>
            setTrip((prev) => (prev ? { ...prev, schedules: nextSchedules } : prev))
          }
        />

        <PackingSection
          shareId={trip.share_id}
          items={trip.packing_items}
          onChange={(nextItems) =>
            setTrip((prev) => (prev ? { ...prev, packing_items: nextItems } : prev))
          }
        />

        <NoteSection
          shareId={trip.share_id}
          notes={trip.notes}
          onChange={(nextNotes) =>
            setTrip((prev) => (prev ? { ...prev, notes: nextNotes } : prev))
          }
        />

        <RagSection key={trip.share_id} shareId={trip.share_id} />
      </div>
    </section>
  );
}
