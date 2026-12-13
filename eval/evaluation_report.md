# RAG 検索精度 評価レポート（Before / After 実測比較）

- **シナリオ**: 京都2泊3日グループ旅行（自由メモ 18 件 / 評価質問 24 問）
- **評価対象**: Before = `substring_baseline`（単純部分一致ベースライン・しきい値なし） vs After = `hybrid`（日本語 Sparse BM25 ＋ 関連度しきい値（ChromaDB 廃止・単一 SQLite オフライン動作））
- **評価トップ件数**: `top_k = 3`
- **実行日時 (UTC)**: 2026-12-13T14:39:49Z
- **実行モード**: オフライン検索評価（API キー・ChromaDB 不要・決定的）

## 1. 総合スコア比較（Before vs After）

| 評価指標 | Before (`substring_baseline`) | After (`hybrid`) | 改善幅 |
| --- | ---: | ---: | ---: |
| **Recall@1**（1位に正解メモ） | 94.4% (17/18) | **100.0%** (18/18) | **+5.6pt** |
| **Recall@3**（上位3件に正解メモ） | 100.0% (18/18) | **100.0%** (18/18) | **+0.0pt** |
| **MRR@3**（平均逆順位） | 0.963 | **1.000** | **+0.037** |
| **記載なし正答率**（誤引用・ハルシネーション抑止） | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |
| **平均検索レイテンシ** | 0.07 ms | 1.10 ms | +1.03 ms |

### スコア比較グラフ（Mermaid）

```mermaid
xychart-beta
    title "RAG Evaluation: Before (substring_baseline) vs After (hybrid) [%]"
    x-axis ["Recall@1", "Recall@3", "MRR@3", "Unanswerable"]
    y-axis "Score (%)" 0 --> 100
    bar [94.4, 100.0, 96.3, 0.0]
    bar [100.0, 100.0, 100.0, 100.0]
```

### スコア比較グラフ（ASCII バー）

```text
Recall@1      Before |███████████████████████░|  94.4%
              After  |████████████████████████| 100.0%

Recall@3      Before |████████████████████████| 100.0%
              After  |████████████████████████| 100.0%

MRR@3         Before |███████████████████████░| 0.963
              After  |████████████████████████| 1.000

Unanswerable  Before |░░░░░░░░░░░░░░░░░░░░░░░░|   0.0%
              After  |████████████████████████| 100.0%
```

## 2. アーキテクチャ進化の経緯（Step 6 ChromaDB 時代との比較）

本プロジェクトでは、Step 6 で ChromaDB 内蔵の英語中心モデル（`all-MiniLM-L6-v2`）の課題を特定し、プランA で `chromadb` と ONNX モデルを完全撤去して **Gemini Embedding API（384次元）＋ Neon `pgvector` ＋ 日本語 BM25** へ統一しました。

| 世代・構成 | Recall@1 | Recall@3 | MRR@3 | 記載なし正答率 | 平均検索レイテンシ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 6 Before: ChromaDB (`all-MiniLM-L6-v2`) のみ・しきい値なし | 50.0% | 72.2% | 0.593 | 0.0% | 47.44 ms |
| Step 6 After: ChromaDB (`all-MiniLM-L6-v2`) + 日本語 BM25 + RRF + しきい値 | 100.0% | 100.0% | 1.000 | 100.0% | 45.90 ms |
| **プランA 今回実測（ChromaDB 廃止・単一 DB）** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **1.10 ms** |

## 3. カテゴリ別スコア比較

| カテゴリ | 問数 | 指標 | Before (`substring_baseline`) | After (`hybrid`) | 改善幅 |
| --- | ---: | --- | ---: | ---: | ---: |
| 固有名詞・直接キーワード (exact) | 6 | Recall@3 (Recall@1) | 100.0% (100.0%) | **100.0%** (**100.0%**) | **+0.0pt** |
| 言い換え・あいまい表現 (paraphrase) | 6 | Recall@3 (Recall@1) | 100.0% (83.3%) | **100.0%** (**100.0%**) | **+0.0pt** |
| 細部・条件確認 (detail) | 6 | Recall@3 (Recall@1) | 100.0% (100.0%) | **100.0%** (**100.0%**) | **+0.0pt** |
| メモに記載なし (unanswerable) | 6 | 記載なし正答率 (`sources=[]`) | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |

## 4. 改善が確認された代表質問例

| ID | カテゴリ | 質問 | 正解メモ | Before 上位3件 | After 上位3件 |
| --- | --- | --- | --- | --- | --- |
| q11 | `paraphrase` | 着物を借りたとき何時までに返せばいい？ | rental_kimono | meeting, rainy_plan, rental_kimono | **rental_kimono** |
| q19 | `unanswerable` | ホテルに大浴場やサウナはありますか？ | `[]`（記載なし） | hotel_checkin, hotel_cancel, emergency | **`[]`** |
| q20 | `unanswerable` | 帰りの飛行機の便名と搭乗口は？ | `[]`（記載なし） | budget, shinkansen, meeting | **`[]`** |
| q21 | `unanswerable` | パスポートやビザは必要ですか？ | `[]`（記載なし） | meeting, shinkansen, hotel_checkin | **`[]`** |
| q22 | `unanswerable` | レンタカーの車種と返却営業所を教えて | `[]`（記載なし） | rental_kimono, emergency, meeting | **`[]`** |
| q23 | `unanswerable` | 朝食バイキングのメニューと営業時間は？ | `[]`（記載なし） | rainy_plan, matcha_cafe, transit | **`[]`** |
| q24 | `unanswerable` | USJのエクスプレスパスはもう買った？ | `[]`（記載なし） | wifi_power, rainy_plan, shinkansen | **`[]`** |

## 5. 全 24 問の詳細実測ログ

| ID | カテゴリ | 質問 | 正解 | Before 結果 | After 結果 |
| --- | --- | --- | --- | --- | --- |
| q01 | `exact` | 行きに乗る新幹線はのぞみ何号？ | shinkansen | ✅@1 (`shinkansen, meeting, budget`) | ✅@1 (`shinkansen, meeting, budget`) |
| q02 | `exact` | 阿闍梨餅はどこで買える？ | souvenir | ✅@1 (`souvenir, rainy_plan, transit`) | ✅@1 (`souvenir, transit`) |
| q03 | `exact` | ホテルカンラ京都のチェックインは何時から？ | hotel_checkin | ✅@1 (`hotel_checkin, locker, hotel_cancel`) | ✅@1 (`hotel_checkin, locker`) |
| q04 | `exact` | 先斗町の京おばんざい 花ももは何時に予約してる？ | dinner_day1 | ✅@1 (`dinner_day1, allergy, shinkansen`) | ✅@1 (`dinner_day1`) |
| q05 | `exact` | 京都駅の手荷物一時預かり所クロークの料金は？ | locker | ✅@1 (`locker, shinkansen, souvenir`) | ✅@1 (`locker, hotel_cancel`) |
| q06 | `exact` | 永観堂の夜間拝観ライトアップは何時まで受付？ | temple_hours | ✅@1 (`temple_hours, emergency, packing_extra`) | ✅@1 (`temple_hours`) |
| q07 | `paraphrase` | 天気が悪くて雨が降ったらどこに行く？ | rainy_plan | ✅@1 (`rainy_plan, matcha_cafe, wifi_power`) | ✅@1 (`rainy_plan`) |
| q08 | `paraphrase` | 宿を直前で取り消すとキャンセル料はどれくらいかかる？ | hotel_cancel | ✅@1 (`hotel_cancel, rental_kimono, hotel_checkin`) | ✅@1 (`hotel_cancel`) |
| q09 | `paraphrase` | お金の立て替えや割り勘はどうやって精算する？ | budget | ✅@1 (`budget, hotel_cancel, rainy_plan`) | ✅@1 (`budget`) |
| q10 | `paraphrase` | 市内の移動で地下鉄やバスのお得な切符はある？ | transit | ✅@1 (`transit, souvenir, locker`) | ✅@1 (`transit`) |
| q11 | `paraphrase` | 着物を借りたとき何時までに返せばいい？ | rental_kimono | △@3 (`meeting, rainy_plan, rental_kimono`) | ✅@1 (`rental_kimono`) |
| q12 | `paraphrase` | 撮った写真をみんなで共有する方法は？ | wifi_power | ✅@1 (`wifi_power, rainy_plan, allergy`) | ✅@1 (`wifi_power`) |
| q13 | `detail` | 1日目の集合場所と時間はどこ？ | meeting | ✅@1 (`meeting, hotel_checkin, dinner_day1`) | ✅@1 (`meeting, rental_kimono`) |
| q14 | `detail` | 食べられない食材がある人やアレルギーの注意点は？ | allergy | ✅@1 (`allergy, packing_extra, hotel_checkin`) | ✅@1 (`allergy`) |
| q15 | `detail` | 嵐山での昼食やカフェの候補は何だった？ | lunch_day2 | ✅@1 (`lunch_day2, matcha_cafe, rainy_plan`) | ✅@1 (`lunch_day2, matcha_cafe`) |
| q16 | `detail` | 祇園の抹茶パフェは何時ごろ行くと空いてる？ | matcha_cafe | ✅@1 (`matcha_cafe, lunch_day2, rental_kimono`) | ✅@1 (`matcha_cafe`) |
| q17 | `detail` | 冷え込み対策の防寒着や靴など持ち物の注意点は？ | packing_extra | ✅@1 (`packing_extra, souvenir, budget`) | ✅@1 (`packing_extra`) |
| q18 | `detail` | 体調不良のときに薬を買えるドラッグストアはある？ | emergency | ✅@1 (`emergency, souvenir, rainy_plan`) | ✅@1 (`emergency`) |
| q19 | `unanswerable` | ホテルに大浴場やサウナはありますか？ | `[]` | ❌誤引用 (`hotel_checkin, hotel_cancel, emergency`) | ✅拒否 (`[]`) |
| q20 | `unanswerable` | 帰りの飛行機の便名と搭乗口は？ | `[]` | ❌誤引用 (`budget, shinkansen, meeting`) | ✅拒否 (`[]`) |
| q21 | `unanswerable` | パスポートやビザは必要ですか？ | `[]` | ❌誤引用 (`meeting, shinkansen, hotel_checkin`) | ✅拒否 (`[]`) |
| q22 | `unanswerable` | レンタカーの車種と返却営業所を教えて | `[]` | ❌誤引用 (`rental_kimono, emergency, meeting`) | ✅拒否 (`[]`) |
| q23 | `unanswerable` | 朝食バイキングのメニューと営業時間は？ | `[]` | ❌誤引用 (`rainy_plan, matcha_cafe, transit`) | ✅拒否 (`[]`) |
| q24 | `unanswerable` | USJのエクスプレスパスはもう買った？ | `[]` | ❌誤引用 (`wifi_power, rainy_plan, shinkansen`) | ✅拒否 (`[]`) |

## 再現方法

```bash
# オフライン評価（API キー不要・SQLite 単一 DB）
python eval/evaluate_rag.py

# オンライン評価（Gemini Embedding 384次元ハイブリッド + 実回答）
python eval/evaluate_rag.py --with-gemini
```
