"""公開運用向けの軽量セキュリティ対策モジュール（標準ライブラリのみ）。

外部ライブラリを増やさずに、以下の安全対策を提供します。
1. スライディングウィンドウ方式のインメモリ・レート制限（Gemini API 無料枠とサーバー保護）
2. クライアント IP の安全な取得（Lambda Function URL / リバースプロキシの X-Forwarded-For 対応）
3. 共有 ID（share_id）の形式検証（制御文字・極端に長い値の拒否）
4. CORS 許可オリジンのパース
5. セキュリティヘッダー付与 ASGI ミドルウェア（CSP / Referrer-Policy / X-Robots-Tag 等）
6. リクエスト本文サイズ上限 ASGI ミドルウェア（64 KB 超過で 413 を返却）

【インメモリ・レート制限の限界について】
このモジュールのレート制限はプロセス内メモリ（辞書＋deque）で管理しています。
AWS Lambda のように同時アクセスで複数インスタンスへスケールアウトする環境では、
カウントは「各インスタンス単位」になります。
小〜中規模のポートフォリオ公開では十分な抑止力になりますが、
大規模本番運用では API Gateway のスロットリング、AWS WAF、または Redis 等の外部ストアを
組み合わせる構成を検討してください。
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
import re
import threading
import time
from typing import Any, Callable

# --- デフォルト設定値（環境変数で上書き可能） ---

DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)

DEFAULT_RATE_LIMIT_RAG_PER_MINUTE = 10
DEFAULT_RATE_LIMIT_RAG_GLOBAL_PER_MINUTE = 60
DEFAULT_RATE_LIMIT_WRITE_PER_MINUTE = 30
RATE_LIMIT_WINDOW_SECONDS = 60

DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB

# 共有 ID は URL-safe な英数字・ハイフン・アンダースコアのみ許可（旧 11 文字も新 22 文字も通す）
SHARE_ID_MAX_LENGTH = 64
SHARE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# 通常の画面配信（/ および /trips/...）向け Content-Security-Policy
# React（Vite ビルド済み）は外部スクリプトやインラインスクリプトを使わないため厳格に設定できる
SPA_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def _get_positive_int_env(name: str, default: int) -> int:
    """正の整数を環境変数から安全に読み込む。未設定や不正値ならデフォルトを返す。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def parse_allowed_origins(raw: str | None = None) -> list[str]:
    """環境変数 ALLOWED_ORIGINS（カンマ区切り）から CORS 許可オリジン一覧を返す。

    未指定時はローカル開発用オリジンのみを許可する（ワイルドカード "*" は使わない）。
    本番の AWS Lambda Function URL や Render ではフロントと API が同一オリジン配信されるため、
    クロスオリジン許可を広げる必要がない。
    """
    source = os.getenv("ALLOWED_ORIGINS", "") if raw is None else raw
    origins = [item.strip().rstrip("/") for item in source.split(",") if item.strip()]
    if not origins:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return origins


def get_rate_limit_rag_per_minute() -> int:
    """RAG 検索 API の 1 IP あたりの 1 分間上限回数を返す。"""
    return _get_positive_int_env("RATE_LIMIT_RAG_PER_MINUTE", DEFAULT_RATE_LIMIT_RAG_PER_MINUTE)


def get_rate_limit_rag_global_per_minute() -> int:
    """RAG 検索 API のインスタンス全体の 1 分間上限回数を返す。"""
    return _get_positive_int_env(
        "RATE_LIMIT_RAG_GLOBAL_PER_MINUTE",
        DEFAULT_RATE_LIMIT_RAG_GLOBAL_PER_MINUTE,
    )


def get_rate_limit_write_per_minute() -> int:
    """書き込み系 API の 1 IP あたりの 1 分間上限回数を返す。"""
    return _get_positive_int_env("RATE_LIMIT_WRITE_PER_MINUTE", DEFAULT_RATE_LIMIT_WRITE_PER_MINUTE)


def get_max_request_body_bytes() -> int:
    """API リクエスト本文の最大バイト数を返す（デフォルト 64 KB）。"""
    return _get_positive_int_env("MAX_REQUEST_BODY_BYTES", DEFAULT_MAX_REQUEST_BODY_BYTES)


def is_valid_share_id(share_id: str) -> bool:
    """share_id が安全な URL-safe 形式かどうかを検証する。

    制御文字・空白・記号・極端に長い文字列（65 文字以上）を弾きつつ、
    既存の短い share_id（旧 11 文字）と強化後の 22 文字の両方を受け入れる。
    """
    return bool(SHARE_ID_PATTERN.fullmatch(share_id))


def get_client_ip(request: Any) -> str:
    """リクエストからクライアント IP を取得する。

    AWS Lambda Function URL やリバースプロキシ経由の場合は X-Forwarded-For の先頭 IP を優先し、
    ヘッダーが無ければ直接接続元（request.client.host）にフォールバックする。
    """
    headers = getattr(request, "headers", None)
    if headers is not None:
        forwarded_for = headers.get("x-forwarded-for", "")
        if forwarded_for:
            first_ip = forwarded_for.split(",")[0].strip()
            if first_ip:
                return first_ip

    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    if host:
        return str(host)

    return "unknown"


class SlidingWindowRateLimiter:
    """標準ライブラリのみで実装した軽量スライディングウィンドウ・レート制限器。

    各キー（クライアント IP や "global"）ごとに「直近 window_seconds 秒以内のリクエスト時刻」を
    deque に保持します。ウィンドウから外れた古い時刻は都度捨てて、現在の件数が上限に達していれば
    429 用の待機秒数（Retry-After）を計算して返します。

    ※ スレッドセーフにするため threading.Lock で排他制御し、メモリ肥大化を防ぐため
       キー数が一定以上になった際に期限切れキーを自動掃除します。
    """

    MAX_TRACKED_KEYS = 2048

    def __init__(self, time_func: Callable[[], float] = time.monotonic) -> None:
        self._time_func = time_func
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune_bucket(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _cleanup_expired_keys(self, cutoff: float) -> None:
        if len(self._buckets) < self.MAX_TRACKED_KEYS:
            return
        stale_keys = [
            key
            for key, bucket in self._buckets.items()
            if not bucket or bucket[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]

    def check_multiple_and_record(
        self,
        checks: list[tuple[str, int]],
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ) -> tuple[bool, int, str | None]:
        """複数条件（例: IP 上限とインスタンス全体上限）を一括チェックし、全て通った場合のみ記録する。

        Returns:
            (許可されたか, Retry-After 秒数, 上限超過したキー名または None)
        """
        now = self._time_func()
        cutoff = now - window_seconds

        with self._lock:
            self._cleanup_expired_keys(cutoff)

            # 先にすべての条件を検証し、1つでも超過していればどのカウンタも増やさずに拒否する
            for key, limit in checks:
                bucket = self._buckets.get(key)
                if bucket is not None:
                    self._prune_bucket(bucket, cutoff)
                    if not bucket:
                        del self._buckets[key]
                        bucket = None

                current_count = len(bucket) if bucket is not None else 0
                if current_count >= limit:
                    if bucket:
                        remaining = window_seconds - (now - bucket[0])
                        retry_after = max(1, math.ceil(remaining))
                    else:
                        retry_after = max(1, window_seconds)
                    return False, retry_after, key

            # すべての条件をクリアしたので時刻を記録する
            for key, _limit in checks:
                bucket = self._buckets.setdefault(key, deque())
                bucket.append(now)

            return True, 0, None

    def check_and_record(
        self,
        key: str,
        limit: int,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ) -> tuple[bool, int]:
        """単一キーのレート制限を検証して記録する。"""
        allowed, retry_after, _exceeded = self.check_multiple_and_record(
            [(key, limit)],
            window_seconds=window_seconds,
        )
        return allowed, retry_after

    def reset(self) -> None:
        """保持しているリクエスト履歴をすべて初期化する（テスト用）。"""
        with self._lock:
            self._buckets.clear()


# アプリ全体で共有するレート制限器インスタンス
rag_rate_limiter = SlidingWindowRateLimiter()
write_rate_limiter = SlidingWindowRateLimiter()


def reset_rate_limiters() -> None:
    """すべてのレート制限カウンタをリセットする（テスト間の干渉防止用）。"""
    rag_rate_limiter.reset()
    write_rate_limiter.reset()


def check_rag_rate_limit(client_ip: str) -> tuple[bool, int, str]:
    """RAG 検索 API のレート制限（IP 単位＋インスタンス全体上限）を判定する。"""
    ip_key = f"ip:{client_ip}"
    global_key = "global"
    allowed, retry_after, exceeded_key = rag_rate_limiter.check_multiple_and_record(
        [
            (ip_key, get_rate_limit_rag_per_minute()),
            (global_key, get_rate_limit_rag_global_per_minute()),
        ],
        window_seconds=RATE_LIMIT_WINDOW_SECONDS,
    )
    if allowed:
        return True, 0, ""
    if exceeded_key == global_key:
        return (
            False,
            retry_after,
            f"現在 AI 質問が混雑しています。約 {retry_after} 秒後にもう一度お試しください。",
        )
    return (
        False,
        retry_after,
        f"AI 質問の回数制限に達しました。約 {retry_after} 秒後にもう一度お試しください。",
    )


def check_write_rate_limit(client_ip: str) -> tuple[bool, int, str]:
    """書き込み系 API のレート制限（IP 単位）を判定する。"""
    allowed, retry_after = write_rate_limiter.check_and_record(
        f"ip:{client_ip}",
        limit=get_rate_limit_write_per_minute(),
        window_seconds=RATE_LIMIT_WINDOW_SECONDS,
    )
    if allowed:
        return True, 0, ""
    return (
        False,
        retry_after,
        f"短時間に操作が集中しました。約 {retry_after} 秒後にもう一度お試しください。",
    )


def _format_size_limit_label(max_bytes: int) -> str:
    """バイト数を読みやすい表記（例: 64 KB）に変換する。"""
    if max_bytes >= 1024 and max_bytes % 1024 == 0:
        return f"{max_bytes // 1024} KB"
    return f"{max_bytes} バイト"


async def _send_payload_too_large(send: Any, max_bytes: int) -> None:
    """HTTP 413 Payload Too Large の JSON レスポンスを直接返す。"""
    payload = json.dumps(
        {
            "detail": (
                f"リクエストのデータサイズが大きすぎます（上限: {_format_size_limit_label(max_bytes)}）。"
                "入力内容を短くしてお試しください。"
            )
        },
        ensure_ascii=False,
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(payload)).encode("latin-1")),
            ],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": payload,
            "more_body": False,
        }
    )


class RequestBodySizeLimitMiddleware:
    """リクエスト本文が上限サイズ（デフォルト 64 KB）を超えたら HTTP 413 を返す ASGI ミドルウェア。

    DoS 攻撃や意図しない巨大 JSON 送信によるメモリ消費を防ぐため、
    Content-Length ヘッダーでの事前チェックと、実受信バイト数の計測を両方行います。
    """

    def __init__(self, app: Any, max_body_bytes: int | None = None) -> None:
        self.app = app
        self._fixed_max_body_bytes = max_body_bytes

    def _get_limit(self) -> int:
        if self._fixed_max_body_bytes is not None:
            return self._fixed_max_body_bytes
        return get_max_request_body_bytes()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        max_bytes = self._get_limit()

        # 1. Content-Length がある場合は本文を読み込む前に上限チェック
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    declared_length = int(value.decode("latin-1").strip())
                except ValueError:
                    declared_length = -1
                if declared_length > max_bytes:
                    await _send_payload_too_large(send, max_bytes)
                    return

        # 2. chunked 送信など Content-Length が無い・異なる場合も実データサイズを検証
        chunks: list[dict[str, Any]] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type == "http.request":
                body = message.get("body", b"")
                total_bytes += len(body)
                if total_bytes > max_bytes:
                    await _send_payload_too_large(send, max_bytes)
                    return
                chunks.append(message)
                if not message.get("more_body", False):
                    break
            else:
                chunks.append(message)
                break

        chunk_iter = iter(chunks)

        async def replay_receive() -> dict[str, Any]:
            try:
                return next(chunk_iter)
            except StopIteration:
                return await receive()

        await self.app(scope, replay_receive, send)


class SecurityHeadersMiddleware:
    """全レスポンスに基本的なセキュリティヘッダーを付与する ASGI ミドルウェア。

    - 全レスポンス: X-Content-Type-Options, X-Frame-Options, Referrer-Policy
    - /trips/ および /api/ 系: X-Robots-Tag（共有 URL や API の検索エンジン登録を防止）
    - 画面 HTML（/ および /trips/...）: React アプリを壊さない Content-Security-Policy
      （※ /docs・/redoc・/openapi.json は Swagger UI を壊さないよう CSP 対象外）
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))

        async def send_with_security_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                existing_names = {name.lower() for name, _ in headers}

                def set_if_missing(name: bytes, value: bytes) -> None:
                    if name.lower() not in existing_names:
                        headers.append((name, value))
                        existing_names.add(name.lower())

                set_if_missing(b"x-content-type-options", b"nosniff")
                set_if_missing(b"x-frame-options", b"DENY")
                set_if_missing(b"referrer-policy", b"no-referrer")

                if (
                    path == "/trips"
                    or path.startswith("/trips/")
                    or path == "/api"
                    or path.startswith("/api/")
                ):
                    set_if_missing(b"x-robots-tag", b"noindex, nofollow")

                if path == "/" or path == "/trips" or path.startswith("/trips/"):
                    set_if_missing(
                        b"content-security-policy",
                        SPA_CONTENT_SECURITY_POLICY.encode("latin-1"),
                    )

                message = {**message, "headers": headers}

            await send(message)

        await self.app(scope, receive, send_with_security_headers)
