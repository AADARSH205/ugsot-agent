"""OpenAI-compatible NVIDIA NIM client with rate-limit pacing and 429 backoff."""

from __future__ import annotations

import base64
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK_VISION_MODELS: tuple[str, ...] = ("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",)


class NvidiaAPIError(RuntimeError):
    """Raised when the NVIDIA NIM API returns an HTTP or payload error."""


class RateLimiter:
    """Thread-safe minimum-interval token pacer to stay cleanly under NIM RPM limits."""

    def __init__(
        self,
        rpm: float = 40.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = (60.0 / rpm) if rpm > 0 else 0.0
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> float:
        """Sleep if needed so consecutive calls respect `min_interval`; return waited seconds."""
        if self.min_interval <= 0:
            return 0.0
        waited = 0.0
        with self._lock:
            now = self._clock()
            if now < self._next_allowed:
                waited = self._next_allowed - now
                self._sleep(waited)
                now = self._clock()
            self._next_allowed = now + self.min_interval
        return waited


class NvidiaChatClient:
    """Fast keep-alive HTTP client for NVIDIA NIM `/chat/completions`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        rpm: float = 40.0,
        max_429_retries: int = 2,
        session: Any = None,
        rate_limiter: RateLimiter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = (api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()
        if not resolved_key and not os.environ.get("PYTEST_CURRENT_TEST"):
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("NVIDIA_API_KEY=") and not stripped.startswith("#"):
                        resolved_key = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        if not resolved_key:
            raise RuntimeError(
                "NVIDIA_API_KEY environment variable is not set. "
                "Export NVIDIA_API_KEY (from build.nvidia.com) before running the agent."
            )

        self._api_key = resolved_key
        self.base_url = (
            base_url or os.environ.get("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
        ).rstrip("/")
        self.model = (
            model
            or os.environ.get("UGS_NVIDIA_MODEL")
            or os.environ.get("UGS_MODEL")
            or DEFAULT_NVIDIA_MODEL
        )
        self.timeout = timeout
        self.max_429_retries = max_429_retries
        self._sleep = sleep_fn
        self._limiter = rate_limiter or RateLimiter(rpm=rpm, sleep_fn=sleep_fn)
        self._disable_json_mode = False
        self._disable_thinking_kwarg = False

        if session is not None:
            self._session = session
        else:
            try:
                import requests

                sess = requests.Session()
                sess.headers.update(
                    {
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    }
                )
                self._session = sess
            except ImportError:
                self._session = None

    def available_models(self) -> list[str]:
        """Use the same credentials and endpoint as inference, including a local .env."""
        if self._session is None:
            raise NvidiaAPIError("Install requests for model discovery")
        response = self._session.get(f"{self.base_url}/models", timeout=10, allow_redirects=False)
        response.raise_for_status()
        return [entry["id"] for entry in response.json()["data"]]

    def _post_json(
        self, url: str, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any], str, dict[str, str]]:
        self._limiter.acquire()
        if self._session is not None:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            raw_text = resp.text
            headers = {k.lower(): str(v) for k, v in getattr(resp, "headers", {}).items()}
            try:
                data = resp.json()
            except ValueError:
                data = {}
            return resp.status_code, data, raw_text, headers

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
                headers = {k.lower(): str(v) for k, v in resp.headers.items()}
                return resp.status, json.loads(raw_text or "{}"), raw_text, headers
        except urllib.error.HTTPError as exc:
            raw_text = exc.read().decode("utf-8", errors="replace")
            headers = {k.lower(): str(v) for k, v in (exc.headers.items() if exc.headers else [])}
            try:
                data = json.loads(raw_text or "{}")
            except ValueError:
                data = {}
            return exc.code, data, raw_text, headers

    def _post_with_retry(
        self, url: str, payload: dict[str, Any], *, max_net_retries: int = 2
    ) -> tuple[int, dict[str, Any], str, dict[str, str]]:
        last_exc: Exception | None = None
        for attempt in range(max_net_retries + 1):
            try:
                return self._post_json(url, payload)
            except (TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt >= max_net_retries:
                    raise NvidiaAPIError(
                        f"Network failure after {attempt + 1} attempts ({type(exc).__name__})"
                    ) from exc
                self._sleep(1.5 * (attempt + 1))
        raise ValueError("Invalid network retry count") from last_exc

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = True,
        disable_thinking: bool = True,
    ) -> str:
        """Call `/chat/completions` with RPM pacing + 429 Retry-After backoff."""
        target_model = model or self.model
        url = f"{self.base_url}/chat/completions"

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and not self._disable_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if disable_thinking and not self._disable_thinking_kwarg:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        status, data, raw_text, headers = self._post_with_retry(url, payload)
        if status == 400 and (
            ("response_format" in raw_text.lower() and not self._disable_json_mode)
            or ("chat_template_kwargs" in raw_text.lower() and not self._disable_thinking_kwarg)
        ):
            lower_err = raw_text.lower()
            drop_keys: set[str] = set()
            if "response_format" in lower_err:
                self._disable_json_mode = True
                drop_keys.add("response_format")
            if "chat_template_kwargs" in lower_err:
                self._disable_thinking_kwarg = True
                drop_keys.add("chat_template_kwargs")
            payload = {k: v for k, v in payload.items() if k not in drop_keys}
            status, data, raw_text, headers = self._post_with_retry(url, payload)

        for attempt in range(max(0, self.max_429_retries)):
            if status not in (429, 500, 502, 503, 504):
                break
            retry_after_raw = headers.get("retry-after", "")
            try:
                backoff = max(0.25, float(retry_after_raw))
                if backoff > self.timeout:
                    break  # Do not retry earlier than the server requested.
            except ValueError:
                backoff = 1.5 * (2**attempt) + random.uniform(0.05, 0.25)
            self._sleep(backoff)
            status, data, raw_text, headers = self._post_with_retry(url, payload)

        if status == 503 and "safety screening" in raw_text.lower():
            raise NvidiaAPIError(
                f"NVIDIA HTTP 503 on {target_model}: content safety screening is temporarily unavailable. Retry later."
            )
        if status in (500, 502, 503, 504) and self.base_url == DEFAULT_NVIDIA_BASE_URL:
            for fallback_model in FALLBACK_VISION_MODELS:
                if fallback_model == target_model:
                    continue
                fallback_payload = dict(payload)
                fallback_payload["model"] = fallback_model
                status, data, raw_text, headers = self._post_with_retry(url, fallback_payload)
                target_model = fallback_model
                payload = fallback_payload
                if status < 400:
                    break

        if status >= 400:
            err_msg = ""
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    err_msg = str(err.get("message", ""))
                elif err:
                    err_msg = str(err)
                elif data.get("detail"):
                    err_msg = str(data["detail"])
            detail = err_msg or raw_text[:400]
            raise NvidiaAPIError(
                f"NVIDIA API error (HTTP {status}) for model '{target_model}': {detail}"
            )

        choices = data.get("choices") or []
        if not choices:
            raise NvidiaAPIError(f"NVIDIA API returned no choices: {raw_text[:300]}")

        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("text")
            ]
            out_text = "\n".join(parts)
        else:
            out_text = str(content or "")

        if not out_text.strip():
            retry_payload = dict(payload)
            retry_payload["max_tokens"] = max(int(payload.get("max_tokens", 1536)), 2048)
            if not self._disable_thinking_kwarg:
                retry_payload["chat_template_kwargs"] = {"enable_thinking": False}
            status, data, raw_text, _ = self._post_with_retry(url, retry_payload)
            if status < 400 and isinstance(data, dict):
                retry_choices = data.get("choices") or []
                if retry_choices:
                    rc = retry_choices[0].get("message", {}).get("content", "")
                    if isinstance(rc, list):
                        out_text = "\n".join(
                            str(item.get("text", ""))
                            for item in rc
                            if isinstance(item, dict) and item.get("text")
                        )
                    else:
                        out_text = str(rc or "")
        if not out_text.strip():
            raise NvidiaAPIError(
                f"No usable completion from {target_model} after retry (HTTP {status})"
            )
        return out_text


def image_to_data_url(image_path: Path) -> str:
    """Encode a PNG/JPEG screenshot as a base64 data URL for OpenAI-compatible vision APIs."""
    mime = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"
