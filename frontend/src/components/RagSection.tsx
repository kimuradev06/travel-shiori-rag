import { useState, type FormEvent } from "react";
import { searchNotesWithRag } from "../api";
import type { RagSearchResponse } from "../types";

interface RagSectionProps {
  shareId: string;
}

/** 旅行メモに質問（ChromaDB + Gemini RAG 検索）セクション */
export function RagSection({ shareId }: RagSectionProps) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<RagSearchResponse | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");

    const trimmedQuery = query.trim();
    if (!trimmedQuery) {
      setError("質問内容を入力してください。");
      return;
    }

    setLoading(true);
    try {
      const response = await searchNotesWithRag(shareId, trimmedQuery, 5);
      setResult(response);
    } catch (err) {
      setResult(null);
      setError(
        err instanceof Error ? err.message : "RAG 検索の実行に失敗しました。"
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="card section-card rag-card">
      <div className="section-header">
        <div className="section-title-group">
          <h2>旅行メモに質問（RAG 検索）</h2>
          <span className="tech-badge tech-badge-ai">ChromaDB + Gemini</span>
        </div>
      </div>
      <p className="section-desc">
        このしおりの自由メモだけを対象に、関連メモを検索して AI が自然言語で回答します。
      </p>

      <form className="stack-form" onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="rag-query">
            質問内容 <span className="required">必須</span>
          </label>
          <div className="inline-form-row">
            <input
              id="rag-query"
              type="text"
              required
              maxLength={1000}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="例：雨の日の代替案あった？"
            />
            <button type="submit" className="btn btn-accent" disabled={loading}>
              {loading ? "検索中..." : "質問する"}
            </button>
          </div>
        </div>
      </form>

      {loading && (
        <div className="rag-loading" role="status">
          <div className="spinner spinner-sm" aria-hidden="true" />
          <span>メモを検索して回答を作成しています...</span>
        </div>
      )}

      {error && (
        <p className="form-error" role="alert" style={{ marginTop: "12px" }}>
          {error}
        </p>
      )}

      {result && !loading && (
        <div className="rag-result">
          <div className="rag-result-header">
            <h3>回答</h3>
            <span
              className={
                result.used_gemini ? "mode-badge is-gemini" : "mode-badge"
              }
            >
              {result.used_gemini ? "Gemini で回答生成" : "関連メモ検索モード"}
            </span>
          </div>

          <div className="rag-answer">{result.answer}</div>

          {result.sources.length > 0 && (
            <div className="rag-sources-section">
              <h4>参照したメモ</h4>
              <ul className="rag-sources-list">
                {result.sources.map((source) => (
                  <li key={source.note_id} className="rag-source-item">
                    <div className="rag-source-meta">
                      {typeof source.distance === "number"
                        ? `メモ #${source.note_id} / ベクトル距離: ${source.distance.toFixed(3)}（小さいほど関連度高）`
                        : `メモ #${source.note_id}`}
                    </div>
                    <div className="rag-source-content">{source.content}</div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
