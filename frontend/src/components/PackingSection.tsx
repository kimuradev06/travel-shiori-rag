import { useState, type FormEvent } from "react";
import {
  createPackingItem,
  deletePackingItem,
  updatePackingItem,
} from "../api";
import type { PackingItem } from "../types";

interface PackingSectionProps {
  shareId: string;
  items: PackingItem[];
  onChange: (nextItems: PackingItem[]) => void;
}

/** 持ち物セクション（SQLite 管理）：一覧表示・チェック切り替え・追加・削除 */
export function PackingSection({
  shareId,
  items,
  onChange,
}: PackingSectionProps) {
  const [name, setName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [error, setError] = useState("");

  const checkedCount = items.filter((item) => item.is_checked).length;

  const handleAdd = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");

    const trimmedName = name.trim();
    if (!trimmedName) {
      setError("持ち物名を入力してください。");
      return;
    }

    setSubmitting(true);
    try {
      const created = await createPackingItem(shareId, trimmedName);
      onChange([...items, created]);
      setName("");
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "持ち物の追加に失敗しました。"
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggle = async (item: PackingItem) => {
    setError("");
    setBusyId(item.id);
    try {
      const updated = await updatePackingItem(
        shareId,
        item.id,
        !item.is_checked
      );
      onChange(items.map((current) => (current.id === item.id ? updated : current)));
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "チェック状態の更新に失敗しました。"
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (itemId: number) => {
    setError("");
    setBusyId(itemId);
    try {
      await deletePackingItem(shareId, itemId);
      onChange(items.filter((item) => item.id !== itemId));
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "持ち物の削除に失敗しました。"
      );
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="card section-card">
      <div className="section-header">
        <div className="section-title-group">
          <h2>持ち物リスト</h2>
          <span className="tech-badge tech-badge-sqlite">SQLite</span>
        </div>
        <span className="count-badge">
          準備済み {checkedCount} / {items.length} 件
        </span>
      </div>

      {items.length === 0 ? (
        <p className="empty-message">
          まだ持ち物がありません。忘れ物防止に追加しましょう。
        </p>
      ) : (
        <ul className="item-list">
          {items.map((item) => (
            <li
              key={item.id}
              className={
                item.is_checked ? "packing-item is-checked" : "packing-item"
              }
            >
              <label className="packing-label">
                <input
                  type="checkbox"
                  className="packing-checkbox"
                  checked={item.is_checked}
                  disabled={busyId === item.id}
                  onChange={() => handleToggle(item)}
                />
                <span className="packing-name">{item.name}</span>
              </label>
              <button
                type="button"
                className="btn-delete"
                disabled={busyId === item.id}
                onClick={() => handleDelete(item.id)}
              >
                削除
              </button>
            </li>
          ))}
        </ul>
      )}

      <form className="sub-form" onSubmit={handleAdd}>
        <h3>持ち物を追加</h3>
        <div className="inline-form-row">
          <label htmlFor="packing-name" className="sr-only">
            持ち物名
          </label>
          <input
            id="packing-name"
            type="text"
            required
            maxLength={200}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="例：モバイルバッテリー"
          />
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? "追加中..." : "追加"}
          </button>
        </div>

        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
      </form>
    </section>
  );
}
