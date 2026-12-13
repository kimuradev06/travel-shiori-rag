# RAG 検索精度 評価レポート（Before / After 実測比較）

- **シナリオ**: 京都2泊3日グループ旅行（自由メモ 18 件 / 評価質問 24 問）
- **評価対象**: Before = `vector_only`（ChromaDB `all-MiniLM-L6-v2` のみ・しきい値なし） vs After = `hybrid`（Dense Vector + 日本語 Sparse BM25 + RRF 融合 + 関連度しきい値）
- **評価トップ件数**: `top_k = 3`
- **実行日時 (UTC)**: 2026-12-13T11:28:59Z
- **Gemini 実回答評価**: オフライン検索評価のみ（API キー不要・決定的）

## 1. 総合スコア比較（Before vs After）

| 評価指標 | Before (`vector_only`) | After (`hybrid`) | 改善幅 |
| --- | ---: | ---: | ---: |
| **Recall@1**（1位に正解メモ） | 50.0% (9/18) | **100.0%** (18/18) | **+50.0pt** |
| **Recall@3**（上位3件に正解メモ） | 72.2% (13/18) | **100.0%** (18/18) | **+27.8pt** |
| **MRR@3**（平均逆順位） | 0.593 | **1.000** | **+0.407** |
| **記載なし正答率**（誤引用・ハルシネーション抑止） | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |
| **平均検索レイテンシ** | 47.44 ms | 45.90 ms | -1.54 ms |

### スコア比較グラフ（Mermaid）

```mermaid
xychart-beta
    title "RAG Evaluation: Before (vector_only) vs After (hybrid) [%]"
    x-axis ["Recall@1", "Recall@3", "MRR@3", "Unanswerable"]
    y-axis "Score (%)" 0 --> 100
    bar [50.0, 72.2, 59.3, 0.0]
    bar [100.0, 100.0, 100.0, 100.0]
```

### スコア比較グラフ（ASCII バー）

```text
Recall@1      Before |████████████░░░░░░░░░░░░|  50.0%
              After  |████████████████████████| 100.0%

Recall@3      Before |█████████████████░░░░░░░|  72.2%
              After  |████████████████████████| 100.0%

MRR@3         Before |██████████████░░░░░░░░░░| 0.593
              After  |████████████████████████| 1.000

Unanswerable  Before |░░░░░░░░░░░░░░░░░░░░░░░░|   0.0%
              After  |████████████████████████| 100.0%
```

## 2. カテゴリ別スコア比較

| カテゴリ | 問数 | 指標 | Before (`vector_only`) | After (`hybrid`) | 改善幅 |
| --- | ---: | --- | ---: | ---: | ---: |
| 固有名詞・直接キーワード (exact) | 6 | Recall@3 (Recall@1) | 83.3% (50.0%) | **100.0%** (**100.0%**) | **+16.7pt** |
| 言い換え・あいまい表現 (paraphrase) | 6 | Recall@3 (Recall@1) | 66.7% (66.7%) | **100.0%** (**100.0%**) | **+33.3pt** |
| 細部・条件確認 (detail) | 6 | Recall@3 (Recall@1) | 66.7% (33.3%) | **100.0%** (**100.0%**) | **+33.3pt** |
| メモに記載なし (unanswerable) | 6 | 記載なし正答率 (`sources=[]`) | 0.0% (0/6) | **100.0%** (6/6) | **+100.0pt** |

## 3. 改善が確認された代表質問例

| ID | カテゴリ | 質問 | 正解メモ | Before 上位3件 | After 上位3件 |
| --- | --- | --- | --- | --- | --- |
| q01 | `exact` | 行きに乗る新幹線はのぞみ何号？ | shinkansen | budget, allergy, shinkansen | **shinkansen, budget, meeting** |
| q03 | `exact` | ホテルカンラ京都のチェックインは何時から？ | hotel_checkin | emergency, locker, hotel_checkin | **hotel_checkin, locker** |
| q06 | `exact` | 永観堂の夜間拝観ライトアップは何時まで受付？ | temple_hours | emergency, allergy, meeting | **temple_hours** |
| q07 | `paraphrase` | 天気が悪くて雨が降ったらどこに行く？ | rainy_plan | allergy, emergency, meeting | **rainy_plan** |
| q11 | `paraphrase` | 着物を借りたとき何時までに返せばいい？ | rental_kimono | emergency, budget, meeting | **rental_kimono** |
| q13 | `detail` | 1日目の集合場所と時間はどこ？ | meeting | rental_kimono, meeting, transit | **meeting, rental_kimono** |
| q15 | `detail` | 嵐山での昼食やカフェの候補は何だった？ | lunch_day2 | budget, lunch_day2, rainy_plan | **lunch_day2, matcha_cafe** |
| q16 | `detail` | 祇園の抹茶パフェは何時ごろ行くと空いてる？ | matcha_cafe | emergency, allergy, budget | **matcha_cafe** |
| q17 | `detail` | 冷え込み対策の防寒着や靴など持ち物の注意点は？ | packing_extra | allergy, budget, emergency | **packing_extra** |
| q19 | `unanswerable` | ホテルに大浴場やサウナはありますか？ | `[]`（記載なし） | emergency, meeting, rental_kimono | **`[]`** |
| q20 | `unanswerable` | 帰りの飛行機の便名と搭乗口は？ | `[]`（記載なし） | budget, allergy, dinner_day1 | **`[]`** |
| q21 | `unanswerable` | パスポートやビザは必要ですか？ | `[]`（記載なし） | locker, emergency, allergy | **`[]`** |
| q22 | `unanswerable` | レンタカーの車種と返却営業所を教えて | `[]`（記載なし） | allergy, emergency, wifi_power | **`[]`** |
| q23 | `unanswerable` | 朝食バイキングのメニューと営業時間は？ | `[]`（記載なし） | meeting, rainy_plan, allergy | **`[]`** |
| q24 | `unanswerable` | USJのエクスプレスパスはもう買った？ | `[]`（記載なし） | locker, allergy, rainy_plan | **`[]`** |

## 4. 全 24 問の詳細実測ログ

| ID | カテゴリ | 質問 | 正解 | Before 結果 | After 結果 |
| --- | --- | --- | --- | --- | --- |
| q01 | `exact` | 行きに乗る新幹線はのぞみ何号？ | shinkansen | △@3 (`budget, allergy, shinkansen`) | ✅@1 (`shinkansen, budget, meeting`) |
| q02 | `exact` | 阿闍梨餅はどこで買える？ | souvenir | ✅@1 (`souvenir, budget, emergency`) | ✅@1 (`souvenir, transit`) |
| q03 | `exact` | ホテルカンラ京都のチェックインは何時から？ | hotel_checkin | △@3 (`emergency, locker, hotel_checkin`) | ✅@1 (`hotel_checkin, locker`) |
| q04 | `exact` | 先斗町の京おばんざい 花ももは何時に予約してる？ | dinner_day1 | ✅@1 (`dinner_day1, allergy, rainy_plan`) | ✅@1 (`dinner_day1`) |
| q05 | `exact` | 京都駅の手荷物一時預かり所クロークの料金は？ | locker | ✅@1 (`locker, rainy_plan, hotel_cancel`) | ✅@1 (`locker, hotel_cancel`) |
| q06 | `exact` | 永観堂の夜間拝観ライトアップは何時まで受付？ | temple_hours | ❌MISS (`emergency, allergy, meeting`) | ✅@1 (`temple_hours`) |
| q07 | `paraphrase` | 天気が悪くて雨が降ったらどこに行く？ | rainy_plan | ❌MISS (`allergy, emergency, meeting`) | ✅@1 (`rainy_plan`) |
| q08 | `paraphrase` | 宿を直前で取り消すとキャンセル料はどれくらいかかる？ | hotel_cancel | ✅@1 (`hotel_cancel, hotel_checkin, allergy`) | ✅@1 (`hotel_cancel`) |
| q09 | `paraphrase` | お金の立て替えや割り勘はどうやって精算する？ | budget | ✅@1 (`budget, hotel_cancel, allergy`) | ✅@1 (`budget`) |
| q10 | `paraphrase` | 市内の移動で地下鉄やバスのお得な切符はある？ | transit | ✅@1 (`transit, emergency, budget`) | ✅@1 (`transit`) |
| q11 | `paraphrase` | 着物を借りたとき何時までに返せばいい？ | rental_kimono | ❌MISS (`emergency, budget, meeting`) | ✅@1 (`rental_kimono`) |
| q12 | `paraphrase` | 撮った写真をみんなで共有する方法は？ | wifi_power | ✅@1 (`wifi_power, allergy, meeting`) | ✅@1 (`wifi_power`) |
| q13 | `detail` | 1日目の集合場所と時間はどこ？ | meeting | △@3 (`rental_kimono, meeting, transit`) | ✅@1 (`meeting, rental_kimono`) |
| q14 | `detail` | 食べられない食材がある人やアレルギーの注意点は？ | allergy | ✅@1 (`allergy, budget, rainy_plan`) | ✅@1 (`allergy`) |
| q15 | `detail` | 嵐山での昼食やカフェの候補は何だった？ | lunch_day2 | △@3 (`budget, lunch_day2, rainy_plan`) | ✅@1 (`lunch_day2, matcha_cafe`) |
| q16 | `detail` | 祇園の抹茶パフェは何時ごろ行くと空いてる？ | matcha_cafe | ❌MISS (`emergency, allergy, budget`) | ✅@1 (`matcha_cafe`) |
| q17 | `detail` | 冷え込み対策の防寒着や靴など持ち物の注意点は？ | packing_extra | ❌MISS (`allergy, budget, emergency`) | ✅@1 (`packing_extra`) |
| q18 | `detail` | 体調不良のときに薬を買えるドラッグストアはある？ | emergency | ✅@1 (`emergency, wifi_power, locker`) | ✅@1 (`emergency`) |
| q19 | `unanswerable` | ホテルに大浴場やサウナはありますか？ | `[]` | ❌誤引用 (`emergency, meeting, rental_kimono`) | ✅拒否 (`[]`) |
| q20 | `unanswerable` | 帰りの飛行機の便名と搭乗口は？ | `[]` | ❌誤引用 (`budget, allergy, dinner_day1`) | ✅拒否 (`[]`) |
| q21 | `unanswerable` | パスポートやビザは必要ですか？ | `[]` | ❌誤引用 (`locker, emergency, allergy`) | ✅拒否 (`[]`) |
| q22 | `unanswerable` | レンタカーの車種と返却営業所を教えて | `[]` | ❌誤引用 (`allergy, emergency, wifi_power`) | ✅拒否 (`[]`) |
| q23 | `unanswerable` | 朝食バイキングのメニューと営業時間は？ | `[]` | ❌誤引用 (`meeting, rainy_plan, allergy`) | ✅拒否 (`[]`) |
| q24 | `unanswerable` | USJのエクスプレスパスはもう買った？ | `[]` | ❌誤引用 (`locker, allergy, rainy_plan`) | ✅拒否 (`[]`) |

## 再現方法

```bash
python eval/evaluate_rag.py
```
