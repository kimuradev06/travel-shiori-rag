import { useState, type FormEvent } from "react";
import { createTrip, extractShareId } from "../api";

interface TopViewProps {
  onOpenTrip: (shareId: string) => void;
}

/**
 * トップ画面（`/`）。
 * 新しいしおりの作成フォームと、既存の共有 ID / URL を入力して開くフォームを提供します。
 */
export function TopView({ onOpenTrip }: TopViewProps) {
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [createError, setCreateError] = useState("");
  const [creating, setCreating] = useState(false);

  const [shareInput, setShareInput] = useState("");
  const [openError, setOpenError] = useState("");

  const handleCreateSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setCreateError("");

    const trimmedTitle = title.trim();
    const trimmedDescription = description.trim();
    if (!trimmedTitle) {
      setCreateError("しおりのタイトルを入力してください。");
      return;
    }

    setCreating(true);
    try {
      const created = await createTrip(trimmedTitle, trimmedDescription);
      setTitle("");
      setDescription("");
      onOpenTrip(created.share_id);
    } catch (err) {
      setCreateError(
        err instanceof Error ? err.message : "しおりの作成に失敗しました。"
      );
    } finally {
      setCreating(false);
    }
  };

  const handleOpenSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setOpenError("");

    const shareId = extractShareId(shareInput);
    if (!shareId) {
      setOpenError("有効な共有 ID または共有 URL を入力してください。");
      return;
    }

    setShareInput("");
    onOpenTrip(shareId);
  };

  return (
    <section>
      <div className="hero">
        <h1>アカウント不要、URL 共有ですぐ使える旅行のしおり</h1>
        <p className="hero-lead">
          旅程や持ち物リストを同行者と手軽に共有できます。
          自由メモに残した候補スポットや雨の日の代替案は、AI（RAG 検索）に自然言語で質問してすぐに見つけられます。
        </p>
      </div>

      <div className="top-grid">
        <section className="card">
          <h2>新しいしおりを作成</h2>
          <p className="section-desc">
            タイトルを入力すると、共有用の URL が自動発行されます。
          </p>

          <form className="stack-form" onSubmit={handleCreateSubmit}>
            <div className="form-group">
              <label htmlFor="trip-title-input">
                しおりのタイトル <span className="required">必須</span>
              </label>
              <input
                id="trip-title-input"
                type="text"
                required
                maxLength={100}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="例：京都2泊3日旅行"
              />
            </div>

            <div className="form-group">
              <label htmlFor="trip-description-input">説明・メモ（任意）</label>
              <textarea
                id="trip-description-input"
                rows={3}
                maxLength={500}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="例：秋の紅葉シーズンに友達と行く京都旅"
              />
            </div>

            {createError && (
              <p className="form-error" role="alert">
                {createError}
              </p>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              disabled={creating}
            >
              {creating ? "作成中..." : "しおりを作成する"}
            </button>
          </form>
        </section>

        <section className="card">
          <h2>既存のしおりを開く</h2>
          <p className="section-desc">
            共有された ID または URL を入力してしおりを表示します。
          </p>

          <form className="stack-form" onSubmit={handleOpenSubmit}>
            <div className="form-group">
              <label htmlFor="open-trip-input">
                共有 ID または 共有 URL <span className="required">必須</span>
              </label>
              <input
                id="open-trip-input"
                type="text"
                required
                maxLength={256}
                value={shareInput}
                onChange={(e) => setShareInput(e.target.value)}
                placeholder="例：aB3dE5fG または http://127.0.0.1:8000/trips/aB3dE5fG"
              />
            </div>

            {openError && (
              <p className="form-error" role="alert">
                {openError}
              </p>
            )}

            <button type="submit" className="btn btn-secondary">
              しおりを開く
            </button>
          </form>
        </section>
      </div>
    </section>
  );
}
