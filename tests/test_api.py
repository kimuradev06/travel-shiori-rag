"""バックエンド API の自動テスト（SQLite CRUD + ChromaDB/Gemini RAG 検索）。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app


class TravelShioriApiTestCase(unittest.TestCase):
    """一時ディレクトリ上の SQLite と ChromaDB を使って全 API をテストする。"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(self.temp_dir.name)
        self.db_path = str(tmp_path / "test_travel_shiori.db")
        self.chroma_path = str(tmp_path / "test_chroma_db")

        self.env_patcher = patch.dict(
            os.environ,
            {
                "SQLITE_DB_PATH": self.db_path,
                "CHROMA_DB_PATH": self.chroma_path,
                "GEMINI_API_KEY": "",
                "GEMINI_MODEL": "gemini-2.5-flash",
            },
            clear=False,
        )
        self.env_patcher.start()

        self.client_cm = TestClient(app)
        self.client = self.client_cm.__enter__()

    def tearDown(self) -> None:
        self.client_cm.__exit__(None, None, None)
        self.env_patcher.stop()
        self.temp_dir.cleanup()

    def _create_trip(self, title: str = "京都旅行", description: str = "2泊3日の旅") -> dict:
        response = self.client.post(
            "/api/trips",
            json={"title": title, "description": description},
        )
        self.assertEqual(response.status_code, 201)
        return response.json()

    def test_health_check(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

        api_response = self.client.get("/api/health")
        self.assertEqual(api_response.status_code, 200)
        self.assertEqual(api_response.json(), {"status": "ok"})

    def test_create_get_and_not_found_trip(self) -> None:
        created = self._create_trip(title="金沢グルメ旅", description="海鮮と兼六園")
        self.assertIn("share_id", created)
        self.assertGreaterEqual(len(created["share_id"]), 8)
        self.assertEqual(created["title"], "金沢グルメ旅")
        self.assertEqual(created["description"], "海鮮と兼六園")

        detail_res = self.client.get(f"/api/trips/{created['share_id']}")
        self.assertEqual(detail_res.status_code, 200)
        detail = detail_res.json()
        self.assertEqual(detail["share_id"], created["share_id"])
        self.assertEqual(detail["schedules"], [])
        self.assertEqual(detail["packing_items"], [])
        self.assertEqual(detail["notes"], [])

        not_found = self.client.get("/api/trips/nonexistent-share-id")
        self.assertEqual(not_found.status_code, 404)

    def test_schedule_create_and_delete(self) -> None:
        trip_a = self._create_trip(title="旅行A")
        trip_b = self._create_trip(title="旅行B")

        add_res = self.client.post(
            f"/api/trips/{trip_a['share_id']}/schedules",
            json={
                "day_label": "1日目",
                "start_time": "10:00",
                "title": "京都駅に集合",
                "location": "京都駅 中央改札",
                "memo": "新幹線のチケットを忘れない",
            },
        )
        self.assertEqual(add_res.status_code, 201)
        schedule = add_res.json()
        self.assertEqual(schedule["title"], "京都駅に集合")
        self.assertEqual(schedule["day_label"], "1日目")

        # 別しおりから削除しようとしても 404 になること
        wrong_trip_del = self.client.delete(
            f"/api/trips/{trip_b['share_id']}/schedules/{schedule['id']}"
        )
        self.assertEqual(wrong_trip_del.status_code, 404)

        # しおり詳細に予定が含まれていること
        detail = self.client.get(f"/api/trips/{trip_a['share_id']}").json()
        self.assertEqual(len(detail["schedules"]), 1)
        self.assertEqual(detail["schedules"][0]["id"], schedule["id"])

        # 正しいしおりから削除できること
        del_res = self.client.delete(
            f"/api/trips/{trip_a['share_id']}/schedules/{schedule['id']}"
        )
        self.assertEqual(del_res.status_code, 200)

        # 削除後は一覧が空になり、再削除は 404
        detail_after = self.client.get(f"/api/trips/{trip_a['share_id']}").json()
        self.assertEqual(detail_after["schedules"], [])
        del_again = self.client.delete(
            f"/api/trips/{trip_a['share_id']}/schedules/{schedule['id']}"
        )
        self.assertEqual(del_again.status_code, 404)

    def test_packing_item_create_update_and_delete(self) -> None:
        trip = self._create_trip(title="北海道旅行")

        add_res = self.client.post(
            f"/api/trips/{trip['share_id']}/packing-items",
            json={"name": "モバイルバッテリー"},
        )
        self.assertEqual(add_res.status_code, 201)
        item = add_res.json()
        self.assertEqual(item["name"], "モバイルバッテリー")
        self.assertFalse(item["is_checked"])

        # チェック状態を True に更新
        patch_res = self.client.patch(
            f"/api/trips/{trip['share_id']}/packing-items/{item['id']}",
            json={"is_checked": True},
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertTrue(patch_res.json()["is_checked"])

        # チェック状態を False に戻す
        patch_res2 = self.client.patch(
            f"/api/trips/{trip['share_id']}/packing-items/{item['id']}",
            json={"is_checked": False},
        )
        self.assertEqual(patch_res2.status_code, 200)
        self.assertFalse(patch_res2.json()["is_checked"])

        # 削除
        del_res = self.client.delete(
            f"/api/trips/{trip['share_id']}/packing-items/{item['id']}"
        )
        self.assertEqual(del_res.status_code, 200)

        detail_after = self.client.get(f"/api/trips/{trip['share_id']}").json()
        self.assertEqual(detail_after["packing_items"], [])

        # 存在しない持ち物への更新・削除は 404
        self.assertEqual(
            self.client.patch(
                f"/api/trips/{trip['share_id']}/packing-items/9999",
                json={"is_checked": True},
            ).status_code,
            404,
        )

    def test_notes_and_rag_search_isolation_and_fallback(self) -> None:
        trip_kyoto = self._create_trip(title="京都旅行")
        trip_okinawa = self._create_trip(title="沖縄旅行")

        # メモが0件の状態で検索しても落ちないこと
        empty_res = self.client.post(
            f"/api/trips/{trip_kyoto['share_id']}/rag/search",
            json={"query": "雨の日の予定は？"},
        )
        self.assertEqual(empty_res.status_code, 200)
        self.assertEqual(empty_res.json()["sources"], [])
        self.assertFalse(empty_res.json()["used_gemini"])

        # しおりA（京都）にメモを2件追加
        note_rain = self.client.post(
            f"/api/trips/{trip_kyoto['share_id']}/notes",
            json={"content": "雨の日の代替案は京都鉄道博物館と錦市場の食べ歩き。"},
        )
        self.assertEqual(note_rain.status_code, 201)
        note_cafe = self.client.post(
            f"/api/trips/{trip_kyoto['share_id']}/notes",
            json={"content": "鴨川沿いの抹茶カフェに行きたい。営業時間は11時から。"},
        )
        self.assertEqual(note_cafe.status_code, 201)

        # しおりB（沖縄）に別メモを追加
        note_okinawa = self.client.post(
            f"/api/trips/{trip_okinawa['share_id']}/notes",
            json={"content": "沖縄では美ら海水族館と国際通りのステーキ屋に行く。"},
        )
        self.assertEqual(note_okinawa.status_code, 201)

        # しおりAで検索しても、しおりB（沖縄）のメモが混ざらないこと
        search_res = self.client.post(
            f"/api/trips/{trip_kyoto['share_id']}/rag/search",
            json={"query": "美ら海水族館とステーキ", "top_k": 5},
        )
        self.assertEqual(search_res.status_code, 200)
        body = search_res.json()
        self.assertFalse(body["used_gemini"])
        self.assertIn("GEMINI_API_KEY が未設定", body["answer"])
        returned_contents = [s["content"] for s in body["sources"]]
        self.assertEqual(len(returned_contents), 2)
        for content in returned_contents:
            self.assertNotIn("美ら海水族館", content)
            self.assertNotIn("沖縄", content)

        # メモを1件削除すると、SQLite と ChromaDB の両方から消えること
        del_note_res = self.client.delete(
            f"/api/trips/{trip_kyoto['share_id']}/notes/{note_cafe.json()['id']}"
        )
        self.assertEqual(del_note_res.status_code, 200)

        detail_kyoto = self.client.get(f"/api/trips/{trip_kyoto['share_id']}").json()
        self.assertEqual(len(detail_kyoto["notes"]), 1)

        search_after_delete = self.client.post(
            f"/api/trips/{trip_kyoto['share_id']}/rag/search",
            json={"query": "抹茶カフェ", "top_k": 5},
        )
        self.assertEqual(search_after_delete.status_code, 200)
        remaining_contents = [s["content"] for s in search_after_delete.json()["sources"]]
        self.assertEqual(len(remaining_contents), 1)
        self.assertNotIn("抹茶カフェ", remaining_contents[0])
        self.assertIn("京都鉄道博物館", remaining_contents[0])

    def test_rag_search_with_mocked_gemini(self) -> None:
        trip = self._create_trip(title="福岡旅行")
        self.client.post(
            f"/api/trips/{trip['share_id']}/notes",
            json={"content": "夜は中洲の屋台でラーメンと明太卵焼きを食べたい。"},
        )

        mock_response = MagicMock()
        mock_response.text = "メモによると、夜は中洲の屋台でラーメンと明太卵焼きを食べる予定です。"

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-test-api-key"}, clear=False),
            patch("backend.rag.genai.Client", return_value=mock_client) as mock_client_cls,
        ):
            res = self.client.post(
                f"/api/trips/{trip['share_id']}/rag/search",
                json={"query": "夜ご飯の候補ある？"},
            )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["used_gemini"])
        self.assertIn("中洲の屋台", body["answer"])
        self.assertEqual(len(body["sources"]), 1)
        self.assertIn("中洲の屋台", body["sources"][0]["content"])

        mock_client_cls.assert_called_once_with(api_key="dummy-test-api-key")
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-2.5-flash")
        self.assertIn("夜ご飯の候補ある？", call_kwargs["contents"])
        self.assertIn("中洲の屋台", call_kwargs["contents"])

    def test_placeholder_api_key_fallback_and_validation(self) -> None:
        # 空白のみのタイトルは 422 バリデーションエラーになること
        blank_res = self.client.post("/api/trips", json={"title": "   "})
        self.assertEqual(blank_res.status_code, 422)

        # 存在しないしおりへの RAG 検索は 404 になること
        missing_rag = self.client.post(
            "/api/trips/missing-id/rag/search",
            json={"query": "カフェ"},
        )
        self.assertEqual(missing_rag.status_code, 404)

        # .env.example のサンプル値のままだとフォールバック回答になること
        trip = self._create_trip(title="サンプルキー確認")
        self.client.post(
            f"/api/trips/{trip['share_id']}/notes",
            json={"content": "お土産は八ツ橋を買う予定。"},
        )
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "your_gemini_api_key_here"},
            clear=False,
        ):
            res = self.client.post(
                f"/api/trips/{trip['share_id']}/rag/search",
                json={"query": "お土産何にする？"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["used_gemini"])
        self.assertIn("GEMINI_API_KEY が未設定", res.json()["answer"])

    def test_frontend_dist_serving_when_built(self) -> None:
        # ビルド済み frontend/dist がある場合に HTML と /assets が配信されること
        dist_dir = Path(self.temp_dir.name) / "mock_dist"
        assets_dir = dist_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "index.html").write_text(
            '<!doctype html><html><body><div id="root"></div><script src="/assets/index-test.js"></script></body></html>',
            encoding="utf-8",
        )
        (assets_dir / "index-test.js").write_text("console.log('ok');", encoding="utf-8")
        (assets_dir / "index-test.css").write_text("body { margin: 0; }", encoding="utf-8")

        with patch.dict(os.environ, {"FRONTEND_DIST_DIR": str(dist_dir)}, clear=False):
            index_res = self.client.get("/")
            self.assertEqual(index_res.status_code, 200)
            self.assertIn("text/html", index_res.headers.get("content-type", ""))
            self.assertIn('<div id="root"></div>', index_res.text)

            trip_page_res = self.client.get("/trips/sample123")
            self.assertEqual(trip_page_res.status_code, 200)
            self.assertIn("text/html", trip_page_res.headers.get("content-type", ""))
            self.assertIn("/assets/index-test.js", trip_page_res.text)

            js_res = self.client.get("/assets/index-test.js")
            self.assertEqual(js_res.status_code, 200)
            self.assertIn("javascript", js_res.headers.get("content-type", ""))

            css_res = self.client.get("/assets/index-test.css")
            self.assertEqual(css_res.status_code, 200)
            self.assertIn("text/css", css_res.headers.get("content-type", ""))

            missing_asset = self.client.get("/assets/does-not-exist.js")
            self.assertEqual(missing_asset.status_code, 404)

    def test_api_works_without_frontend_dist(self) -> None:
        # frontend/dist が未ビルドでも API は正常に動作し、/ は 404 を返すこと
        missing_dist = Path(self.temp_dir.name) / "nonexistent_dist"
        with patch.dict(os.environ, {"FRONTEND_DIST_DIR": str(missing_dist)}, clear=False):
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertEqual(self.client.get("/docs").status_code, 200)
            created = self._create_trip(title="未ビルド時のAPI確認")
            self.assertEqual(created["title"], "未ビルド時のAPI確認")

            self.assertEqual(self.client.get("/").status_code, 404)
            self.assertEqual(self.client.get("/trips/sample123").status_code, 404)
            self.assertEqual(self.client.get("/assets/index.js").status_code, 404)

    def test_nested_data_directories_are_created_automatically(self) -> None:
        # 存在しない深い階層の SQLITE_DB_PATH / CHROMA_DB_PATH でも自動作成されて動作すること
        with tempfile.TemporaryDirectory() as nested_base:
            nested_sqlite = Path(nested_base) / "app" / "data" / "nested_sqlite" / "shiori.db"
            nested_chroma = Path(nested_base) / "app" / "data" / "nested_chroma" / "chroma_db"
            self.assertFalse(nested_sqlite.parent.exists())
            self.assertFalse(nested_chroma.exists())

            with patch.dict(
                os.environ,
                {
                    "SQLITE_DB_PATH": str(nested_sqlite),
                    "CHROMA_DB_PATH": str(nested_chroma),
                    "GEMINI_API_KEY": "",
                },
                clear=False,
            ):
                with TestClient(app) as nested_client:
                    self.assertTrue(nested_sqlite.is_file())
                    self.assertTrue(nested_chroma.is_dir())

                    health_res = nested_client.get("/api/health")
                    self.assertEqual(health_res.status_code, 200)
                    self.assertEqual(health_res.json(), {"status": "ok"})

                    trip_res = nested_client.post(
                        "/api/trips",
                        json={"title": "ネストパス確認旅行", "description": "自動ディレクトリ作成テスト"},
                    )
                    self.assertEqual(trip_res.status_code, 201)
                    share_id = trip_res.json()["share_id"]

                    note_res = nested_client.post(
                        f"/api/trips/{share_id}/notes",
                        json={"content": "空港近くのカフェで朝ごはんを食べる予定。"},
                    )
                    self.assertEqual(note_res.status_code, 201)

                    rag_res = nested_client.post(
                        f"/api/trips/{share_id}/rag/search",
                        json={"query": "朝ごはんはどこ？"},
                    )
                    self.assertEqual(rag_res.status_code, 200)
                    self.assertEqual(len(rag_res.json()["sources"]), 1)
                    self.assertIn("空港近くのカフェ", rag_res.json()["sources"][0]["content"])

    def test_chroma_cache_dir_reads_prebundled_model_readonly(self) -> None:
        # CHROMA_CACHE_DIR 指定時に読み取り専用モデルキャッシュから再ダウンロードなしで動作すること
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        from backend import rag

        # 既存のローカルキャッシュ（未取得なら初回取得）をテスト用の読み取り専用領域へ複製する
        default_model_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = default_model_dir
        ONNXMiniLM_L6_V2()._download_model_if_not_exists()

        with tempfile.TemporaryDirectory() as ro_base:
            ro_cache_root = Path(ro_base) / "chroma_cache"
            ro_onnx_dir = ro_cache_root / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME / "onnx"
            ro_onnx_dir.mkdir(parents=True, exist_ok=True)

            source_onnx_dir = default_model_dir / "onnx"
            for src_file in source_onnx_dir.iterdir():
                if src_file.is_file():
                    (ro_onnx_dir / src_file.name).symlink_to(src_file)

            # キャッシュ領域を読み取り専用にする（Lambda のルート FS 再現）
            ro_onnx_dir.chmod(0o555)
            ro_onnx_dir.parent.chmod(0o555)
            ro_cache_root.chmod(0o555)

            tmp_home = Path(ro_base) / "empty_home"
            tmp_home.mkdir()
            try:
                with (
                    patch.dict(
                        os.environ,
                        {
                            "CHROMA_CACHE_DIR": str(ro_cache_root),
                            "HOME": str(tmp_home),
                            "SQLITE_DB_PATH": str(tmp_home / "shiori.db"),
                            "CHROMA_DB_PATH": str(tmp_home / "chroma_db"),
                            "GEMINI_API_KEY": "",
                        },
                        clear=False,
                    ),
                    patch.object(
                        ONNXMiniLM_L6_V2,
                        "_download",
                        side_effect=AssertionError("事前キャッシュがあるのにモデル再ダウンロードが呼ばれました"),
                    ),
                ):
                    configured_dir = rag.configure_chroma_onnx_cache()
                    self.assertEqual(
                        configured_dir,
                        ro_cache_root / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME,
                    )

                    with TestClient(app) as ro_client:
                        trip_res = ro_client.post(
                            "/api/trips",
                            json={"title": "読み取り専用キャッシュ確認", "description": "Lambda 互換テスト"},
                        )
                        self.assertEqual(trip_res.status_code, 201)
                        share_id = trip_res.json()["share_id"]

                        note_res = ro_client.post(
                            f"/api/trips/{share_id}/notes",
                            json={"content": "雨の日は美術館と地下街カフェでのんびり過ごす。"},
                        )
                        self.assertEqual(note_res.status_code, 201)

                        rag_res = ro_client.post(
                            f"/api/trips/{share_id}/rag/search",
                            json={"query": "雨の日の過ごし方は？"},
                        )
                        self.assertEqual(rag_res.status_code, 200)
                        self.assertEqual(len(rag_res.json()["sources"]), 1)
                        self.assertIn("美術館", rag_res.json()["sources"][0]["content"])
            finally:
                # 一時ディレクトリ削除前に書き込み権限を戻し、参照先もデフォルトへ戻す
                ro_cache_root.chmod(0o755)
                ro_onnx_dir.parent.chmod(0o755)
                ro_onnx_dir.chmod(0o755)
                rag.configure_chroma_onnx_cache()


if __name__ == "__main__":
    unittest.main()
