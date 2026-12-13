import { useCallback, useEffect, useState, type MouseEvent } from "react";
import { getShareIdFromPathname } from "./api";
import { TopView } from "./components/TopView";
import { TripView } from "./components/TripView";

/**
 * アプリ全体のルートコンポーネント。
 * URL パス（`/` と `/trips/{share_id}`）に応じてトップ画面としおり画面を切り替えます。
 */
export default function App() {
  const [shareId, setShareId] = useState<string | null>(() =>
    getShareIdFromPathname(window.location.pathname)
  );

  // ブラウザの戻る／進むボタンに追従する
  useEffect(() => {
    const handlePopState = () => {
      setShareId(getShareIdFromPathname(window.location.pathname));
    };
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  const navigateToTop = useCallback(() => {
    if (window.location.pathname !== "/") {
      window.history.pushState({}, "", "/");
    }
    setShareId(null);
    document.title = "旅行のしおり＋RAG";
  }, []);

  const navigateToTrip = useCallback((nextShareId: string) => {
    const targetPath = `/trips/${encodeURIComponent(nextShareId)}`;
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
    setShareId(nextShareId);
  }, []);

  const handleBrandClick = (event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    navigateToTop();
  };

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="container header-inner">
          <a href="/" className="brand-link" onClick={handleBrandClick}>
            <span className="brand-title">旅行のしおり＋RAG</span>
            <span className="brand-subtitle">予定・持ち物管理 &amp; AI メモ検索</span>
          </a>
        </div>
      </header>

      <main className="container main-content">
        {shareId === null ? (
          <TopView onOpenTrip={navigateToTrip} />
        ) : (
          <TripView shareId={shareId} onBackToTop={navigateToTop} />
        )}
      </main>

      <footer className="site-footer">
        <div className="container">
          <p>旅行のしおり＋RAGアプリ &mdash; React / TypeScript / FastAPI / PostgreSQL (pgvector) / Gemini</p>
        </div>
      </footer>
    </div>
  );
}
