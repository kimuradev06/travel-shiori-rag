"""ChromaDB と Gemini を使った自由メモの保存・削除・RAG 検索処理。"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

# .env ファイルがあれば環境変数として読み込む（既存の環境変数は上書きしない）
load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_CHROMA_DB_PATH = "chroma_db"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
COLLECTION_NAME = "trip_notes"
PLACEHOLDER_API_KEYS = {"", "your_gemini_api_key_here"}


def get_chroma_db_path() -> str:
    """環境変数 CHROMA_DB_PATH から ChromaDB の保存先パスを取得する。"""
    return os.getenv("CHROMA_DB_PATH", "").strip() or DEFAULT_CHROMA_DB_PATH


def configure_chroma_onnx_cache() -> Path:
    """環境変数 CHROMA_CACHE_DIR に応じて ONNX 埋め込みモデルの参照先を設定する。

    AWS Lambda のようなルート FS が読み取り専用の環境では、HOME=/tmp にしつつ
    イメージ内に事前組み込みしたモデル領域（例: /opt/chroma_cache）を
    CHROMA_CACHE_DIR で指定することで、再ダウンロードなしで安全に読み込める。
    """
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    cache_dir = os.getenv("CHROMA_CACHE_DIR", "").strip()
    if cache_dir:
        model_dir = Path(cache_dir) / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME
    else:
        model_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME

    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = model_dir
    return model_dir


def ensure_chroma_db_dir() -> Path:
    """ChromaDB の保存先ディレクトリを準備し、ONNX モデル参照先も反映する。"""
    configure_chroma_onnx_cache()
    chroma_dir = Path(get_chroma_db_path())
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chroma_dir


def get_gemini_api_key() -> str:
    """環境変数 GEMINI_API_KEY を取得する。"""
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_model() -> str:
    """環境変数 GEMINI_MODEL から使用する Gemini モデル名を取得する。"""
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def get_notes_collection():
    """自由メモ用の ChromaDB コレクションを取得（なければ作成）する。"""
    chroma_dir = ensure_chroma_db_dir()
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def make_chroma_id(note_id: int) -> str:
    """SQLite の note_id から ChromaDB 用のドキュメント ID を作る。"""
    return f"note_{note_id}"


def add_note_to_vector_store(share_id: str, note_id: int, content: str) -> None:
    """自由メモを ChromaDB に登録する（share_id をメタデータに保存）。"""
    collection = get_notes_collection()
    collection.upsert(
        ids=[make_chroma_id(note_id)],
        documents=[content],
        metadatas=[{"share_id": share_id, "note_id": note_id}],
    )


def delete_note_from_vector_store(note_id: int) -> None:
    """指定した自由メモを ChromaDB から削除する。"""
    collection = get_notes_collection()
    collection.delete(ids=[make_chroma_id(note_id)])


def _build_fallback_answer(sources: list[dict], reason: str) -> str:
    """Gemini を使わずに返すフォールバック回答を組み立てる。"""
    lines = [reason, "", "関連するメモ:"]
    for source in sources:
        lines.append(f"- {source['content']}")
    return "\n".join(lines)


def _generate_answer_with_gemini(query: str, sources: list[dict], api_key: str) -> str:
    """検索ヒットしたメモを根拠に Gemini で日本語の回答を生成する。"""
    notes_text = "\n".join(f"- {source['content']}" for source in sources)
    prompt = (
        "あなたは旅行のしおりアプリのサポートAIです。\n"
        "以下の「登録済みメモ」の情報だけをもとに、ユーザーの質問に日本語でわかりやすく簡潔に答えてください。\n"
        "メモに書かれていない内容は推測せず、「メモに記載がありませんでした」と伝えてください。\n\n"
        f"【登録済みメモ】\n{notes_text}\n\n"
        f"【質問】\n{query}"
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=get_gemini_model(),
        contents=prompt,
    )
    return (response.text or "").strip()


def search_notes_with_rag(share_id: str, query: str, top_k: int = 5) -> dict:
    """指定したしおりのメモだけを対象に RAG 検索を行う。"""
    collection = get_notes_collection()

    # 必ず where={"share_id": share_id} でそのしおりのメモだけに絞り込む
    existing = collection.get(where={"share_id": share_id}, include=[])
    total_notes = len(existing.get("ids", []))
    if total_notes == 0:
        return {
            "query": query,
            "answer": "このしおりにはまだ自由メモが登録されていません。メモを追加してから検索してください。",
            "sources": [],
            "used_gemini": False,
        }

    n_results = min(top_k, total_notes)
    result = collection.query(
        query_texts=[query],
        n_results=n_results,
        where={"share_id": share_id},
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    sources: list[dict] = []
    for index, doc in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None
        sources.append(
            {
                "note_id": int(metadata.get("note_id", 0)),
                "content": doc,
                "distance": float(distance) if distance is not None else None,
            }
        )

    api_key = get_gemini_api_key()
    if api_key in PLACEHOLDER_API_KEYS:
        answer = _build_fallback_answer(
            sources,
            "GEMINI_API_KEY が未設定のため関連メモのみ表示しています。",
        )
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "used_gemini": False,
        }

    try:
        answer = _generate_answer_with_gemini(query=query, sources=sources, api_key=api_key)
        if not answer:
            answer = _build_fallback_answer(
                sources,
                "Gemini から空の応答が返ったため関連メモのみ表示しています。",
            )
            return {
                "query": query,
                "answer": answer,
                "sources": sources,
                "used_gemini": False,
            }
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "used_gemini": True,
        }
    except Exception as exc:
        logger.warning("Gemini API 呼び出しでエラーが発生しました: %s", exc)
        answer = _build_fallback_answer(
            sources,
            "Gemini API の呼び出しに失敗したため関連メモのみ表示しています。",
        )
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "used_gemini": False,
        }
