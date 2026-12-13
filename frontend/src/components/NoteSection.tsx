import { useState, type FormEvent } from "react";
import { createNote, deleteNote } from "../api";
import type { Note } from "../types";

interface NoteSectionProps {
  shareId: string;
  notes: Note[];
  onChange: (nextNotes: Note[]) => void;
}

/** 自由メモセクション（pgvector / SQLite + Gemini Embedding）：一覧表示・追加・削除 */
export function NoteSection({ shareId, notes, onChange }: NoteSectionProps) {
  const [content, setContent] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [error, setError] = useState("");

  const handleAdd = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");

    const trimmedContent = content.trim();
    if (!trimmedContent) {
      setError("メモ内容を入力してください。");
      return;
    }

    setSubmitting(true);
    try {
      const created = await createNote(shareId, trimmedContent);
      onChange([...notes, created]);
      setContent("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "メモの追加に失敗しました。");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (noteId: number) => {
    setError("");
    setDeletingId(noteId);
    try {
      await deleteNote(shareId, noteId);
      onChange(notes.filter((note) => note.id !== noteId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "メモの削除に失敗しました。");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <section className="card section-card">
      <div className="section-header">
        <div className="section-title-group">
          <h2>自由メモ</h2>
          <span className="tech-badge tech-badge-vector">pgvector + Gemini Embedding</span>
        </div>
        <span className="count-badge">{notes.length} 件</span>
      </div>
      <p className="section-desc">
        行きたいカフェ、雨の日の代替案、下調べ情報などを自由に残せます。登録したメモは下の AI 質問（RAG 検索）の対象になります。
      </p>

      {notes.length === 0 ? (
        <p className="empty-message">
          まだ自由メモがありません。メモを追加すると下の AI 質問で検索できるようになります。
        </p>
      ) : (
        <ul className="item-list">
          {notes.map((note) => (
            <li key={note.id} className="note-item">
              <div className="note-content">{note.content}</div>
              <button
                type="button"
                className="btn-delete"
                disabled={deletingId === note.id}
                onClick={() => handleDelete(note.id)}
              >
                削除
              </button>
            </li>
          ))}
        </ul>
      )}

      <form className="sub-form" onSubmit={handleAdd}>
        <h3>自由メモを追加</h3>
        <div className="form-group">
          <label htmlFor="note-content">
            メモ内容 <span className="required">必須</span>
          </label>
          <textarea
            id="note-content"
            rows={3}
            required
            maxLength={1000}
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="例：雨の日は京都鉄道博物館に行くのが良さそう。鴨川沿いの抹茶カフェは11時オープン。"
          />
        </div>

        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}

        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? "登録中..." : "メモを追加"}
        </button>
      </form>
    </section>
  );
}
