import { useState, type FormEvent } from "react";
import { createSchedule, deleteSchedule, sortSchedules } from "../api";
import type { Schedule } from "../types";

interface ScheduleSectionProps {
  shareId: string;
  schedules: Schedule[];
  onChange: (nextSchedules: Schedule[]) => void;
}

/** 予定セクション（SQLite 管理）：一覧表示・追加・削除 */
export function ScheduleSection({
  shareId,
  schedules,
  onChange,
}: ScheduleSectionProps) {
  const [dayLabel, setDayLabel] = useState("");
  const [startTime, setStartTime] = useState("");
  const [title, setTitle] = useState("");
  const [location, setLocation] = useState("");
  const [memo, setMemo] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [error, setError] = useState("");

  const sortedSchedules = sortSchedules(schedules);

  const handleAdd = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");

    const trimmedTitle = title.trim();
    if (!trimmedTitle) {
      setError("予定タイトルを入力してください。");
      return;
    }

    setSubmitting(true);
    try {
      const created = await createSchedule(shareId, {
        day_label: dayLabel.trim(),
        start_time: startTime.trim(),
        title: trimmedTitle,
        location: location.trim(),
        memo: memo.trim(),
      });
      onChange([...schedules, created]);
      setDayLabel("");
      setStartTime("");
      setTitle("");
      setLocation("");
      setMemo("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "予定の追加に失敗しました。");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (scheduleId: number) => {
    setError("");
    setDeletingId(scheduleId);
    try {
      await deleteSchedule(shareId, scheduleId);
      onChange(schedules.filter((item) => item.id !== scheduleId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "予定の削除に失敗しました。");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <section className="card section-card">
      <div className="section-header">
        <div className="section-title-group">
          <h2>予定（スケジュール）</h2>
          <span className="tech-badge tech-badge-sqlite">SQLite</span>
        </div>
        <span className="count-badge">{sortedSchedules.length} 件</span>
      </div>

      {sortedSchedules.length === 0 ? (
        <p className="empty-message">
          まだ予定がありません。下のフォームから追加できます。
        </p>
      ) : (
        <ul className="item-list">
          {sortedSchedules.map((schedule) => (
            <li key={schedule.id} className="schedule-item">
              <div className="schedule-body">
                {(schedule.day_label || schedule.start_time) && (
                  <div className="schedule-meta">
                    {schedule.day_label && (
                      <span className="schedule-day-badge">
                        {schedule.day_label}
                      </span>
                    )}
                    {schedule.start_time && (
                      <span className="schedule-time-badge">
                        {schedule.start_time}
                      </span>
                    )}
                  </div>
                )}
                <div className="schedule-title">{schedule.title}</div>
                {schedule.location && (
                  <div className="schedule-detail">場所: {schedule.location}</div>
                )}
                {schedule.memo && (
                  <div className="schedule-detail">メモ: {schedule.memo}</div>
                )}
              </div>
              <button
                type="button"
                className="btn-delete"
                disabled={deletingId === schedule.id}
                onClick={() => handleDelete(schedule.id)}
              >
                削除
              </button>
            </li>
          ))}
        </ul>
      )}

      <form className="sub-form" onSubmit={handleAdd}>
        <h3>予定を追加</h3>
        <div className="form-row-2">
          <div className="form-group">
            <label htmlFor="schedule-day">日程・ラベル</label>
            <input
              id="schedule-day"
              type="text"
              maxLength={50}
              value={dayLabel}
              onChange={(e) => setDayLabel(e.target.value)}
              placeholder="例：1日目"
            />
          </div>
          <div className="form-group">
            <label htmlFor="schedule-time">時間</label>
            <input
              id="schedule-time"
              type="text"
              maxLength={50}
              value={startTime}
              onChange={(e) => setStartTime(e.target.value)}
              placeholder="例：10:00"
            />
          </div>
        </div>

        <div className="form-group">
          <label htmlFor="schedule-title">
            予定タイトル <span className="required">必須</span>
          </label>
          <input
            id="schedule-title"
            type="text"
            required
            maxLength={200}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="例：京都駅に集合"
          />
        </div>

        <div className="form-group">
          <label htmlFor="schedule-location">場所</label>
          <input
            id="schedule-location"
            type="text"
            maxLength={200}
            value={location}
            onChange={(e) => setLocation(e.target.value)}
            placeholder="例：京都駅 中央改札"
          />
        </div>

        <div className="form-group">
          <label htmlFor="schedule-memo">メモ</label>
          <textarea
            id="schedule-memo"
            rows={2}
            maxLength={1000}
            value={memo}
            onChange={(e) => setMemo(e.target.value)}
            placeholder="例：新幹線はのぞみ15号"
          />
        </div>

        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}

        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? "追加中..." : "予定を追加"}
        </button>
      </form>
    </section>
  );
}
