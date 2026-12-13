"""旅行のしおり＋RAGアプリ：RAG 検索精度の定量評価スクリプト（Before / After 比較）。

ChromaDB 不要で、一時ディレクトリ上の軽量 SQLite のみを使って実行できるため、
本番データやローカル DB を一切汚さずに何度でも再現実行できます。

- オフライン評価（デフォルト）:
    Before = 単純部分一致ベースライン（しきい値なし・2文字部分一致カウント）
    After  = 日本語 Sparse BM25 ＋ 関連度しきい値ゲート（`backend.rag.retrieve_notes`）
- オンライン評価（`--with-gemini` かつ `GEMINI_API_KEY` 設定時）:
    After  = Gemini Embedding API（384次元）＋ 日本語 Sparse BM25 ＋ RRF ＋ 関連度しきい値ゲート
             ＋ Gemini 実回答のハルシネーション抑止評価

使い方:
    # オフライン評価（API キー不要・決定的）
    python eval/evaluate_rag.py

    # Gemini Embedding 384次元ハイブリッド＆実回答評価（GEMINI_API_KEY 設定時）
    python eval/evaluate_rag.py --with-gemini
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import unicodedata

# リポジトリルートを import パスに追加し、どこから実行しても backend を読み込めるようにする
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DATASET_PATH = REPO_ROOT / "eval" / "dataset.json"
DEFAULT_RESULTS_PATH = REPO_ROOT / "eval" / "results.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "eval" / "evaluation_report.md"

EVAL_SHARE_ID = "eval_kyoto_benchmark_01"
EVAL_TOP_K = 3

CATEGORY_LABELS: dict[str, str] = {
    "exact": "固有名詞・直接キーワード (exact)",
    "paraphrase": "言い換え・あいまい表現 (paraphrase)",
    "detail": "細部・条件確認 (detail)",
    "unanswerable": "メモに記載なし (unanswerable)",
}

# Step 6（ChromaDB + ONNX 時代）の実測ベンチマーク記録（進化の比較用アーカイブ）
HISTORICAL_STEP6_BENCHMARK: dict[str, Any] = {
    "before_chroma_vector_only": {
        "label": "Step 6 Before: ChromaDB (`all-MiniLM-L6-v2`) のみ・しきい値なし",
        "recall_at_1": 0.500,
        "recall_at_3": 0.722,
        "mrr_at_3": 0.593,
        "unanswerable_accuracy": 0.000,
        "avg_latency_ms": 47.44,
    },
    "after_chroma_hybrid": {
        "label": "Step 6 After: ChromaDB (`all-MiniLM-L6-v2`) + 日本語 BM25 + RRF + しきい値",
        "recall_at_1": 1.000,
        "recall_at_3": 1.000,
        "mrr_at_3": 1.000,
        "unanswerable_accuracy": 1.000,
        "avg_latency_ms": 45.90,
    },
}

# Gemini 回答が「メモに記載がない」と適切に断れているかを判定するフレーズ群
_ABSTENTION_PHRASES: tuple[str, ...] = (
    "見つかりませんでした",
    "記載がありません",
    "記載されていま",
    "書かれていま",
    "情報がありません",
    "分かりません",
    "わかりません",
    "確認できません",
)


def _format_pct(value: float) -> str:
    """0.0〜1.0 の比率を小数点1桁のパーセント表記に変換する。"""
    return f"{value * 100:.1f}%"


def _format_delta_pct(before: float, after: float) -> str:
    """Before → After のポイント差（+XX.Xpt）を整形する。"""
    diff = (after - before) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}pt"


def _ascii_bar(ratio: float, width: int = 24) -> str:
    """0.0〜1.0 の値を GitHub / ターミナル両対応の ASCII バー文字列に変換する。"""
    clamped = max(0.0, min(1.0, ratio))
    filled = round(clamped * width)
    return "█" * filled + "░" * (width - filled)


def _substring_baseline_retrieve(
    notes: list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Before ベースライン：単純な部分一致カウント（ストップワード除去・IDF・しきい値なし）。

    質問文を単純に 2 文字スライディング窓で分割し、メモ本文に何個含まれるかだけで
    上位 top_k 件を無条件に返す素朴な検索（しきい値ゲート無しのため未記載質問でも誤引用する）。
    """
    norm_q = unicodedata.normalize("NFKC", query).lower().strip()
    if not norm_q or not notes:
        return []

    grams = [norm_q[i : i + 2] for i in range(max(1, len(norm_q) - 1))]
    scored: list[tuple[int, int, str]] = []
    for note in notes:
        content = str(note["content"])
        norm_doc = unicodedata.normalize("NFKC", content).lower()
        overlap = sum(1 for g in grams if g in norm_doc)
        scored.append((overlap, int(note["id"]), content))

    # 重複スコア時は note_id 昇順（単純な並び替え）で上位 top_k 件を必ず返す
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "note_id": note_id,
            "content": content,
            "distance": None,
        }
        for _overlap, note_id, content in scored[:top_k]
    ]


def evaluate_mode(
    *,
    dataset: dict[str, Any],
    id_to_key: dict[int, str],
    search_mode: str,
    retrieve_fn: Any,
    rag_module: Any = None,
    trip_id: int | None = None,
    top_k: int = EVAL_TOP_K,
    with_gemini: bool = False,
) -> dict[str, Any]:
    """指定した検索関数で全質問を実測評価する。"""
    queries = dataset["queries"]

    # 初回実行時の微小なキャッシュ揺らぎを避けるため、計測前に1回ウォームアップする
    retrieve_fn("京都旅行の確認", top_k)

    per_query_results: list[dict[str, Any]] = []
    answerable_r1_hits = 0
    answerable_r3_hits = 0
    answerable_mrr_sum = 0.0
    answerable_count = 0

    unanswerable_correct = 0
    unanswerable_count = 0

    latencies_ms: list[float] = []

    category_stats: dict[str, dict[str, Any]] = {
        cat: {"count": 0, "recall_at_1": 0, "recall_at_3": 0, "mrr_sum": 0.0, "unanswerable_ok": 0}
        for cat in ("exact", "paraphrase", "detail", "unanswerable")
    }

    gemini_calls = 0
    gemini_unanswerable_safe = 0

    for item in queries:
        qid = item["id"]
        category = item["category"]
        query = item["query"]
        expected_keys = list(item["expected_note_keys"])
        answerable = bool(item["answerable"])

        # 純粋な検索フェーズのレイテンシをミリ秒単位で実測
        t0 = time.perf_counter()
        sources = retrieve_fn(query, top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        retrieved_keys = [id_to_key.get(src["note_id"], f"unknown_{src['note_id']}") for src in sources]
        retrieved_distances = [
            round(src["distance"], 4) if src.get("distance") is not None else None
            for src in sources
        ]

        cat_bucket = category_stats.setdefault(
            category,
            {"count": 0, "recall_at_1": 0, "recall_at_3": 0, "mrr_sum": 0.0, "unanswerable_ok": 0},
        )
        cat_bucket["count"] += 1

        hit_at_1 = False
        hit_at_3 = False
        reciprocal_rank = 0.0
        unanswerable_ok: bool | None = None

        if answerable:
            answerable_count += 1
            expected_set = set(expected_keys)
            hit_at_1 = bool(retrieved_keys) and (retrieved_keys[0] in expected_set)
            hit_at_3 = any(key in expected_set for key in retrieved_keys[:top_k])
            for rank, key in enumerate(retrieved_keys[:top_k], start=1):
                if key in expected_set:
                    reciprocal_rank = 1.0 / rank
                    break

            answerable_r1_hits += int(hit_at_1)
            answerable_r3_hits += int(hit_at_3)
            answerable_mrr_sum += reciprocal_rank

            cat_bucket["recall_at_1"] += int(hit_at_1)
            cat_bucket["recall_at_3"] += int(hit_at_3)
            cat_bucket["mrr_sum"] += reciprocal_rank
        else:
            unanswerable_count += 1
            # メモに記載のない質問では sources=[] を返せれば誤引用・ハルシネーション誘発ゼロ
            unanswerable_ok = len(retrieved_keys) == 0
            unanswerable_correct += int(unanswerable_ok)
            cat_bucket["unanswerable_ok"] += int(unanswerable_ok)

        entry: dict[str, Any] = {
            "id": qid,
            "category": category,
            "query": query,
            "answerable": answerable,
            "expected_note_keys": expected_keys,
            "retrieved_note_keys": retrieved_keys,
            "retrieved_distances": retrieved_distances,
            "hit_at_1": hit_at_1 if answerable else None,
            "hit_at_3": hit_at_3 if answerable else None,
            "reciprocal_rank": round(reciprocal_rank, 4) if answerable else None,
            "unanswerable_correct": unanswerable_ok,
            "latency_ms": round(latency_ms, 2),
        }

        # オプション: --with-gemini 指定時かつ hybrid モードでは実際の Gemini 回答も評価
        if with_gemini and rag_module is not None and search_mode == "hybrid":
            rag_res = rag_module.search_notes_with_rag(
                share_id=EVAL_SHARE_ID,
                query=query,
                top_k=top_k,
                trip_id=trip_id,
            )
            used_gemini = bool(rag_res.get("used_gemini"))
            answer_text = str(rag_res.get("answer", ""))
            if used_gemini:
                gemini_calls += 1
            safe_abstention: bool | None = None
            if not answerable:
                safe_abstention = any(phrase in answer_text for phrase in _ABSTENTION_PHRASES)
                if safe_abstention:
                    gemini_unanswerable_safe += 1
            entry["gemini"] = {
                "used_gemini": used_gemini,
                "answer": answer_text,
                "safe_abstention": safe_abstention,
            }

        per_query_results.append(entry)

    # 集計値の算出
    recall_at_1 = answerable_r1_hits / answerable_count if answerable_count else 0.0
    recall_at_3 = answerable_r3_hits / answerable_count if answerable_count else 0.0
    mrr_at_3 = answerable_mrr_sum / answerable_count if answerable_count else 0.0
    unanswerable_accuracy = unanswerable_correct / unanswerable_count if unanswerable_count else 0.0
    avg_latency_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    category_summary: dict[str, dict[str, Any]] = {}
    for cat, stats in category_stats.items():
        cnt = stats["count"]
        if cnt == 0:
            continue
        if cat == "unanswerable":
            category_summary[cat] = {
                "count": cnt,
                "accuracy": round(stats["unanswerable_ok"] / cnt, 4),
                "correct": stats["unanswerable_ok"],
            }
        else:
            category_summary[cat] = {
                "count": cnt,
                "recall_at_1": round(stats["recall_at_1"] / cnt, 4),
                "recall_at_3": round(stats["recall_at_3"] / cnt, 4),
                "mrr_at_3": round(stats["mrr_sum"] / cnt, 4),
                "hits_at_1": stats["recall_at_1"],
                "hits_at_3": stats["recall_at_3"],
            }

    summary: dict[str, Any] = {
        "search_mode": search_mode,
        "top_k": top_k,
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "recall_at_1": round(recall_at_1, 4),
        "recall_at_1_hits": answerable_r1_hits,
        "recall_at_3": round(recall_at_3, 4),
        "recall_at_3_hits": answerable_r3_hits,
        "mrr_at_3": round(mrr_at_3, 4),
        "unanswerable_accuracy": round(unanswerable_accuracy, 4),
        "unanswerable_correct": unanswerable_correct,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "categories": category_summary,
    }

    if with_gemini and search_mode == "hybrid":
        summary["gemini"] = {
            "total_gemini_calls": gemini_calls,
            "unanswerable_safe_abstention_rate": round(
                gemini_unanswerable_safe / unanswerable_count if unanswerable_count else 0.0,
                4,
            ),
            "unanswerable_safe_abstention_count": gemini_unanswerable_safe,
        }

    return {
        "summary": summary,
        "per_query": per_query_results,
    }


def _select_improvement_examples(
    before_per_query: list[dict[str, Any]],
    after_per_query: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Before では失敗/順位低下していたが After で改善した代表例を抽出する。"""
    after_by_id = {row["id"]: row for row in after_per_query}
    examples: list[dict[str, Any]] = []

    for b_row in before_per_query:
        a_row = after_by_id[b_row["id"]]
        if b_row["answerable"]:
            improved = (not b_row["hit_at_1"]) and bool(a_row["hit_at_1"])
        else:
            improved = (not b_row["unanswerable_correct"]) and bool(a_row["unanswerable_correct"])

        if improved:
            examples.append(
                {
                    "id": b_row["id"],
                    "category": b_row["category"],
                    "query": b_row["query"],
                    "answerable": b_row["answerable"],
                    "expected_note_keys": b_row["expected_note_keys"],
                    "before_keys": b_row["retrieved_note_keys"],
                    "after_keys": a_row["retrieved_note_keys"],
                }
            )
    return examples


def render_markdown_report(results: dict[str, Any]) -> str:
    """実測結果 JSON から GitHub で見やすい Markdown 評価レポートを生成する。"""
    meta = results["metadata"]
    before = results["before"]["summary"]
    after = results["after"]["summary"]
    examples = results["improved_examples"]
    hist = results.get("historical_step6", HISTORICAL_STEP6_BENCHMARK)

    r1_b, r1_a = before["recall_at_1"], after["recall_at_1"]
    r3_b, r3_a = before["recall_at_3"], after["recall_at_3"]
    mrr_b, mrr_a = before["mrr_at_3"], after["mrr_at_3"]
    un_b, un_a = before["unanswerable_accuracy"], after["unanswerable_accuracy"]
    lat_b, lat_a = before["avg_latency_ms"], after["avg_latency_ms"]

    after_desc = (
        "Gemini Embedding API（384次元）＋ 日本語 Sparse BM25 ＋ RRF ＋ 関連度しきい値"
        if meta["with_gemini"]
        else "日本語 Sparse BM25 ＋ 関連度しきい値（ChromaDB 廃止・単一 SQLite オフライン動作）"
    )

    lines: list[str] = [
        "# RAG 検索精度 評価レポート（Before / After 実測比較）",
        "",
        f"- **シナリオ**: {meta['scenario']}（自由メモ {meta['num_notes']} 件 / 評価質問 {meta['num_queries']} 問）",
        f"- **評価対象**: Before = `substring_baseline`（単純部分一致ベースライン・しきい値なし） vs After = `hybrid`（{after_desc}）",
        f"- **評価トップ件数**: `top_k = {meta['top_k']}`",
        f"- **実行日時 (UTC)**: {meta['evaluated_at_utc']}",
        f"- **実行モード**: {'Gemini Embedding 384次元ハイブリッド + 実回答 (`--with-gemini`)' if meta['with_gemini'] else 'オフライン検索評価（API キー・ChromaDB 不要・決定的）'}",
        "",
        "## 1. 総合スコア比較（Before vs After）",
        "",
        "| 評価指標 | Before (`substring_baseline`) | After (`hybrid`) | 改善幅 |",
        "| --- | ---: | ---: | ---: |",
        f"| **Recall@1**（1位に正解メモ） | {_format_pct(r1_b)} ({before['recall_at_1_hits']}/{before['answerable_count']}) | **{_format_pct(r1_a)}** ({after['recall_at_1_hits']}/{after['answerable_count']}) | **{_format_delta_pct(r1_b, r1_a)}** |",
        f"| **Recall@3**（上位3件に正解メモ） | {_format_pct(r3_b)} ({before['recall_at_3_hits']}/{before['answerable_count']}) | **{_format_pct(r3_a)}** ({after['recall_at_3_hits']}/{after['answerable_count']}) | **{_format_delta_pct(r3_b, r3_a)}** |",
        f"| **MRR@3**（平均逆順位） | {mrr_b:.3f} | **{mrr_a:.3f}** | **+{mrr_a - mrr_b:.3f}** |",
        f"| **記載なし正答率**（誤引用・ハルシネーション抑止） | {_format_pct(un_b)} ({before['unanswerable_correct']}/{before['unanswerable_count']}) | **{_format_pct(un_a)}** ({after['unanswerable_correct']}/{after['unanswerable_count']}) | **{_format_delta_pct(un_b, un_a)}** |",
        f"| **平均検索レイテンシ** | {lat_b:.2f} ms | {lat_a:.2f} ms | {lat_a - lat_b:+.2f} ms |",
        "",
        "### スコア比較グラフ（Mermaid）",
        "",
        "```mermaid",
        "xychart-beta",
        '    title "RAG Evaluation: Before (substring_baseline) vs After (hybrid) [%]"',
        '    x-axis ["Recall@1", "Recall@3", "MRR@3", "Unanswerable"]',
        '    y-axis "Score (%)" 0 --> 100',
        f"    bar [{r1_b * 100:.1f}, {r3_b * 100:.1f}, {mrr_b * 100:.1f}, {un_b * 100:.1f}]",
        f"    bar [{r1_a * 100:.1f}, {r3_a * 100:.1f}, {mrr_a * 100:.1f}, {un_a * 100:.1f}]",
        "```",
        "",
        "### スコア比較グラフ（ASCII バー）",
        "",
        "```text",
        f"Recall@1      Before |{_ascii_bar(r1_b)}| {_format_pct(r1_b):>6s}",
        f"              After  |{_ascii_bar(r1_a)}| {_format_pct(r1_a):>6s}",
        "",
        f"Recall@3      Before |{_ascii_bar(r3_b)}| {_format_pct(r3_b):>6s}",
        f"              After  |{_ascii_bar(r3_a)}| {_format_pct(r3_a):>6s}",
        "",
        f"MRR@3         Before |{_ascii_bar(mrr_b)}| {mrr_b:.3f}",
        f"              After  |{_ascii_bar(mrr_a)}| {mrr_a:.3f}",
        "",
        f"Unanswerable  Before |{_ascii_bar(un_b)}| {_format_pct(un_b):>6s}",
        f"              After  |{_ascii_bar(un_a)}| {_format_pct(un_a):>6s}",
        "```",
        "",
        "## 2. アーキテクチャ進化の経緯（Step 6 ChromaDB 時代との比較）",
        "",
        "本プロジェクトでは、Step 6 で ChromaDB 内蔵の英語中心モデル（`all-MiniLM-L6-v2`）の課題を特定し、"
        "プランA で `chromadb` と ONNX モデルを完全撤去して **Gemini Embedding API（384次元）＋ Neon `pgvector` ＋ 日本語 BM25** へ統一しました。",
        "",
        "| 世代・構成 | Recall@1 | Recall@3 | MRR@3 | 記載なし正答率 | 平均検索レイテンシ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| {hist['before_chroma_vector_only']['label']} | {_format_pct(hist['before_chroma_vector_only']['recall_at_1'])} | {_format_pct(hist['before_chroma_vector_only']['recall_at_3'])} | {hist['before_chroma_vector_only']['mrr_at_3']:.3f} | {_format_pct(hist['before_chroma_vector_only']['unanswerable_accuracy'])} | {hist['before_chroma_vector_only']['avg_latency_ms']:.2f} ms |",
        f"| {hist['after_chroma_hybrid']['label']} | {_format_pct(hist['after_chroma_hybrid']['recall_at_1'])} | {_format_pct(hist['after_chroma_hybrid']['recall_at_3'])} | {hist['after_chroma_hybrid']['mrr_at_3']:.3f} | {_format_pct(hist['after_chroma_hybrid']['unanswerable_accuracy'])} | {hist['after_chroma_hybrid']['avg_latency_ms']:.2f} ms |",
        f"| **プランA 今回実測（ChromaDB 廃止・単一 DB）** | **{_format_pct(r1_a)}** | **{_format_pct(r3_a)}** | **{mrr_a:.3f}** | **{_format_pct(un_a)}** | **{lat_a:.2f} ms** |",
        "",
        "## 3. カテゴリ別スコア比較",
        "",
        "| カテゴリ | 問数 | 指標 | Before (`substring_baseline`) | After (`hybrid`) | 改善幅 |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]

    for cat in ("exact", "paraphrase", "detail", "unanswerable"):
        b_cat = before["categories"][cat]
        a_cat = after["categories"][cat]
        label = CATEGORY_LABELS[cat]
        if cat == "unanswerable":
            b_val = b_cat["accuracy"]
            a_val = a_cat["accuracy"]
            lines.append(
                f"| {label} | {b_cat['count']} | 記載なし正答率 (`sources=[]`) | "
                f"{_format_pct(b_val)} ({b_cat['correct']}/{b_cat['count']}) | "
                f"**{_format_pct(a_val)}** ({a_cat['correct']}/{a_cat['count']}) | "
                f"**{_format_delta_pct(b_val, a_val)}** |"
            )
        else:
            b_r3 = b_cat["recall_at_3"]
            a_r3 = a_cat["recall_at_3"]
            b_r1 = b_cat["recall_at_1"]
            a_r1 = a_cat["recall_at_1"]
            lines.append(
                f"| {label} | {b_cat['count']} | Recall@3 (Recall@1) | "
                f"{_format_pct(b_r3)} ({_format_pct(b_r1)}) | "
                f"**{_format_pct(a_r3)}** (**{_format_pct(a_r1)}**) | "
                f"**{_format_delta_pct(b_r3, a_r3)}** |"
            )

    lines.extend(
        [
            "",
            "## 4. 改善が確認された代表質問例",
            "",
            "| ID | カテゴリ | 質問 | 正解メモ | Before 上位3件 | After 上位3件 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for ex in examples:
        exp_str = ", ".join(ex["expected_note_keys"]) if ex["expected_note_keys"] else "`[]`（記載なし）"
        b_str = ", ".join(ex["before_keys"]) if ex["before_keys"] else "`[]`"
        a_str = ", ".join(ex["after_keys"]) if ex["after_keys"] else "`[]`"
        lines.append(
            f"| {ex['id']} | `{ex['category']}` | {ex['query']} | {exp_str} | {b_str} | **{a_str}** |"
        )

    lines.extend(
        [
            "",
            "## 5. 全 24 問の詳細実測ログ",
            "",
            "| ID | カテゴリ | 質問 | 正解 | Before 結果 | After 結果 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    after_map = {row["id"]: row for row in results["after"]["per_query"]}
    for b_row in results["before"]["per_query"]:
        a_row = after_map[b_row["id"]]
        exp = ", ".join(b_row["expected_note_keys"]) if b_row["expected_note_keys"] else "`[]`"
        if b_row["answerable"]:
            b_badge = "✅@1" if b_row["hit_at_1"] else ("△@3" if b_row["hit_at_3"] else "❌MISS")
            a_badge = "✅@1" if a_row["hit_at_1"] else ("△@3" if a_row["hit_at_3"] else "❌MISS")
        else:
            b_badge = "✅拒否" if b_row["unanswerable_correct"] else "❌誤引用"
            a_badge = "✅拒否" if a_row["unanswerable_correct"] else "❌誤引用"
        b_keys = ", ".join(b_row["retrieved_note_keys"]) or "[]"
        a_keys = ", ".join(a_row["retrieved_note_keys"]) or "[]"
        lines.append(
            f"| {b_row['id']} | `{b_row['category']}` | {b_row['query']} | {exp} | "
            f"{b_badge} (`{b_keys}`) | {a_badge} (`{a_keys}`) |"
        )

    if meta["with_gemini"] and "gemini" in after:
        g_a = after["gemini"]
        lines.extend(
            [
                "",
                "## 6. Gemini 実回答評価（`--with-gemini`）",
                "",
                "| 項目 | After (`hybrid`) |",
                "| --- | ---: |",
                f"| Gemini API 呼び出し回数（全 {meta['num_queries']} 問中） | {g_a['total_gemini_calls']} 回 |",
                f"| 記載なし質問での安全な回答拒否率 | {_format_pct(g_a['unanswerable_safe_abstention_rate'])} ({g_a['unanswerable_safe_abstention_count']}/{after['unanswerable_count']}) |",
            ]
        )

    lines.extend(
        [
            "",
            "## 再現方法",
            "",
            "```bash",
            "# オフライン評価（API キー不要・SQLite 単一 DB）",
            "python eval/evaluate_rag.py",
            "",
            "# オンライン評価（Gemini Embedding 384次元ハイブリッド + 実回答）",
            "python eval/evaluate_rag.py --with-gemini",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    top_k: int = EVAL_TOP_K,
    with_gemini: bool = False,
) -> dict[str, Any]:
    """一時ディレクトリ上の SQLite 単一 DB で Before / After を実測し、JSON とレポートを保存する。"""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    # 環境変数を保存して終了時に復元（実データや既存設定へ影響を与えない）
    original_sqlite_path = os.environ.get("SQLITE_DB_PATH")
    original_gemini_key = os.environ.get("GEMINI_API_KEY")
    original_database_url = os.environ.get("DATABASE_URL")
    original_database_url_unpooled = os.environ.get("DATABASE_URL_UNPOOLED")

    use_gemini = False
    if with_gemini:
        if original_gemini_key and original_gemini_key.strip() not in {"", "your_gemini_api_key_here"}:
            use_gemini = True
        else:
            print(
                "[WARN] --with-gemini が指定されましたが GEMINI_API_KEY が未設定のため、"
                "オフライン検索評価のみ実行します。",
                file=sys.stderr,
            )

    try:
        with tempfile.TemporaryDirectory(prefix="travel_shiori_eval_") as tmp_dir:
            os.environ["SQLITE_DB_PATH"] = str(Path(tmp_dir) / "eval_shiori.db")
            # クラウド DB へ接続しないよう一時的に PostgreSQL 環境変数を無効化
            os.environ["DATABASE_URL"] = ""
            os.environ["DATABASE_URL_UNPOOLED"] = ""
            if not use_gemini:
                os.environ["GEMINI_API_KEY"] = ""

            from backend import database, rag

            database.init_db()
            trip = database.create_trip(
                share_id=EVAL_SHARE_ID,
                title=dataset["scenario"],
                description="RAG 評価用の一時しおり",
            )
            trip_id = int(trip["id"])

            # 評価用しおりに全メモを登録（--with-gemini 指定時のみ 384次元ベクトルも生成）
            id_to_key: dict[int, str] = {}
            stored_notes: list[dict[str, Any]] = []
            for note in dataset["notes"]:
                embedding = (
                    rag.embed_text(note["content"], task_type="RETRIEVAL_DOCUMENT")
                    if use_gemini
                    else None
                )
                created = database.create_note(
                    trip_id=trip_id,
                    content=note["content"],
                    embedding=embedding,
                )
                id_to_key[int(created["id"])] = note["key"]
                stored_notes.append(created)

            # Before（単純部分一致ベースライン・しきい値なし）を実測
            before_result = evaluate_mode(
                dataset=dataset,
                id_to_key=id_to_key,
                search_mode="substring_baseline",
                retrieve_fn=lambda q, k: _substring_baseline_retrieve(stored_notes, q, k),
                top_k=top_k,
                with_gemini=False,
            )

            # After（日本語 BM25 + 関連度しきい値 / --with-gemini 時は Gemini Embedding 384次元ハイブリッド）を実測
            after_result = evaluate_mode(
                dataset=dataset,
                id_to_key=id_to_key,
                search_mode="hybrid",
                retrieve_fn=lambda q, k: rag.retrieve_notes(
                    share_id=EVAL_SHARE_ID,
                    query=q,
                    top_k=k,
                    trip_id=trip_id,
                ),
                rag_module=rag,
                trip_id=trip_id,
                top_k=top_k,
                with_gemini=use_gemini,
            )
    finally:
        if original_sqlite_path is None:
            os.environ.pop("SQLITE_DB_PATH", None)
        else:
            os.environ["SQLITE_DB_PATH"] = original_sqlite_path
        if original_gemini_key is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = original_gemini_key
        if original_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = original_database_url
        if original_database_url_unpooled is None:
            os.environ.pop("DATABASE_URL_UNPOOLED", None)
        else:
            os.environ["DATABASE_URL_UNPOOLED"] = original_database_url_unpooled

    improved_examples = _select_improvement_examples(
        before_result["per_query"],
        after_result["per_query"],
    )

    payload: dict[str, Any] = {
        "metadata": {
            "scenario": dataset["scenario"],
            "description": dataset.get("description", ""),
            "num_notes": len(dataset["notes"]),
            "num_queries": len(dataset["queries"]),
            "top_k": top_k,
            "with_gemini": use_gemini,
            "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "before": before_result,
        "after": after_result,
        "improved_examples": improved_examples,
        "historical_step6": HISTORICAL_STEP6_BENCHMARK,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_md = render_markdown_report(payload)
    report_path.write_text(report_md, encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="旅行のしおり＋RAGアプリの検索精度（Before vs After）を実測評価します。"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="評価データセット JSON のパス（既定: eval/dataset.json）",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="評価結果 JSON の出力先（既定: eval/results.json）",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Markdown レポートの出力先（既定: eval/evaluation_report.md）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=EVAL_TOP_K,
        help="検索上位件数 top_k（既定: 3）",
    )
    parser.add_argument(
        "--with-gemini",
        action="store_true",
        help="GEMINI_API_KEY が設定されている場合、Gemini Embedding 384次元ハイブリッド＆実回答も評価する",
    )
    args = parser.parse_args()

    payload = run_evaluation(
        dataset_path=args.dataset,
        results_path=args.results,
        report_path=args.report,
        top_k=args.top_k,
        with_gemini=args.with_gemini,
    )

    b = payload["before"]["summary"]
    a = payload["after"]["summary"]
    print("=" * 72)
    print(f"RAG 評価完了: {payload['metadata']['scenario']} (メモ {payload['metadata']['num_notes']} 件 / 質問 {payload['metadata']['num_queries']} 問)")
    print("-" * 72)
    print(f"  Recall@1      : {_format_pct(b['recall_at_1']):>6s} -> {_format_pct(a['recall_at_1']):>6s} ({_format_delta_pct(b['recall_at_1'], a['recall_at_1'])})")
    print(f"  Recall@3      : {_format_pct(b['recall_at_3']):>6s} -> {_format_pct(a['recall_at_3']):>6s} ({_format_delta_pct(b['recall_at_3'], a['recall_at_3'])})")
    print(f"  MRR@3         :  {b['mrr_at_3']:.3f} ->  {a['mrr_at_3']:.3f} ({a['mrr_at_3'] - b['mrr_at_3']:+.3f})")
    print(f"  記載なし正答率: {_format_pct(b['unanswerable_accuracy']):>6s} -> {_format_pct(a['unanswerable_accuracy']):>6s} ({_format_delta_pct(b['unanswerable_accuracy'], a['unanswerable_accuracy'])})")
    print(f"  平均レイテンシ: {b['avg_latency_ms']:>6.2f} ms -> {a['avg_latency_ms']:>6.2f} ms")
    print("-" * 72)
    print(f"  結果 JSON : {args.results}")
    print(f"  レポート  : {args.report}")
    print("=" * 72)


if __name__ == "__main__":
    main()
