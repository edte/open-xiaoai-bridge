"""OpenAI-compatible service manager.

This module talks to any OpenAI-compatible Chat Completions endpoint,
including Hermes Agent API server mode.
"""

import asyncio
import time
import uuid
from collections.abc import Callable
from typing import Any

import aiohttp

from core.utils.base import get_env
from core.utils.config import ConfigManager
from core.utils.logger import logger
from core.utils.chat_history import append_turn

_STRONG_SENTENCE_ENDS = frozenset("。！？!?\n；;")
_SOFT_CLAUSE_ENDS = frozenset("，,、：:")


def extract_ready_sentences(
    buffer: str,
    *,
    min_chars: int = 8,
    max_clause_chars: int = 40,
) -> tuple[list[str], str]:
    """Split a streaming text buffer into ready-to-speak sentences and remainder."""
    ready: list[str] = []
    remaining = buffer

    while remaining:
        split_at = -1
        for idx, ch in enumerate(remaining):
            if ch in _STRONG_SENTENCE_ENDS:
                candidate = remaining[: idx + 1].strip()
                if len(candidate) >= min_chars or (ch == "\n" and candidate):
                    split_at = idx + 1
                    break
            elif ch == "." and idx + 1 < len(remaining) and remaining[idx + 1].isspace():
                candidate = remaining[: idx + 1].strip()
                if len(candidate) >= max(min_chars, 12):
                    split_at = idx + 1
                    break

        if split_at == -1 and len(remaining.strip()) >= max_clause_chars:
            # Flush at a soft pause for very long unbroken sentences so TTS
            # starts speaking without waiting for the end of a long paragraph.
            for idx in range(len(remaining) - 1, -1, -1):
                if remaining[idx] in _SOFT_CLAUSE_ENDS:
                    candidate = remaining[: idx + 1].strip()
                    if len(candidate) >= min_chars:
                        split_at = idx + 1
                        break

        if split_at == -1:
            break

        chunk = remaining[:split_at].strip()
        remaining = remaining[split_at:].lstrip()
        if chunk:
            ready.append(chunk)

    return ready, remaining


class OpenAIManager:
    """Manager for OpenAI-compatible chat backends."""

    XIAOAI_TTS_SPEAKER = "xiaoai"

    _initialized = False
    _reload_listener_registered = False
    _enabled = False
    _base_url = "http://127.0.0.1:8000/v1"
    _transport = "http"
    _ws_sessions: dict[str, str] = {}
    _ws_last_activity: dict[str, float] = {}
    _ws_locks: dict[str, asyncio.Lock] = {}
    _session_idle_timeout = 1200.0
    _api_key = ""
    _model = "gpt-4o-mini"
    _session_key = "agent:default:open-xiaoai-bridge"
    # Optional header used to send session_key to the server (e.g. Hermes'
    # "X-Hermes-Session-Key" for long-term memory scoping). Standard OpenAI /
    # Ollama / LM Studio ignore the unknown header; set empty to disable.
    _session_header = "X-Hermes-Session-Key"
    _system_prompt = ""
    _temperature: float | None = None
    _max_tokens: int | None = None
    _timeout = 120
    _history_max_messages = 20
    _extra_body: dict[str, Any] = {}
    _tts_provider: str | None = None
    _tts_speaker = None
    _session_tts_speakers: dict[str, str] = {}
    _tts_speed = 1.0
    _streaming_tts = True
    _rule_prompt = ""
    _rule_prompt_url = ""
    _rule_prompt_cache: str | None = None
    _rule_prompt_cache_ts: float = 0.0
    _rule_prompt_cache_ttl: float = 5.0
    _rule_prompt_for_skill = ""
    _sessions: dict[str, list[dict[str, str]]] = {}
    _response_events: dict[str, asyncio.Future] = {}
    _response_texts: dict[str, str] = {}
    _response_tts_speakers: dict[str, str | None] = {}
    last_error: str | None = None

    @classmethod
    def initialize_from_config(cls, enabled: bool | None = None):
        logger.info("[OpenAI] Initializing from config...")
        cls.reload_from_config(enabled=enabled)
        cls._initialized = True

    @classmethod
    def reload_from_config(cls, enabled: bool | None = None):
        """Refresh OpenAI settings from config.py."""
        config_manager = ConfigManager.instance()
        if not cls._reload_listener_registered:
            config_manager.add_reload_listener(
                lambda _old, _new: cls.reload_from_config()
            )
            cls._reload_listener_registered = True

        config = config_manager.get_app_config("openai", {})

        if enabled is not None:
            cls._enabled = enabled
        else:
            env_enabled = get_env("OPENAI_ENABLE")
            cls._enabled = (
                env_enabled.lower() in ("1", "true", "yes")
                if env_enabled is not None
                else False
            )

        cls._base_url = str(config.get("base_url", "http://127.0.0.1:8000/v1")).rstrip("/")
        cls._transport = str(config.get("transport", "http"))
        cls._api_key = str(config.get("api_key", "") or "")
        cls._model = str(config.get("model", "gpt-4o-mini"))
        cls._session_key = str(config.get("session_key", "agent:default:open-xiaoai-bridge"))
        cls._session_header = str(config.get("session_header", "X-Hermes-Session-Key") or "").strip()
        cls._system_prompt = str(config.get("system_prompt", "") or "")
        cls._timeout = int(config.get("response_timeout", 120))
        cls._session_idle_timeout = max(0.0, float(config.get("session_idle_timeout", 1200)))
        cls._history_max_messages = max(0, int(config.get("history_max_messages", 20)))
        cls._temperature = cls._optional_float(config.get("temperature"))
        cls._max_tokens = cls._optional_int(config.get("max_tokens"))
        cls._extra_body = config.get("extra_body", {})
        if not isinstance(cls._extra_body, dict):
            cls._extra_body = {}
        configured_provider = config.get("tts_provider")
        cls._tts_provider = (
            str(configured_provider).strip().lower()
            if configured_provider
            else None
        )
        cls._tts_speaker = config.get("tts_speaker", None)
        cls._session_tts_speakers = (
            {
                str(key): str(value)
                for key, value in config.get("session_tts_speakers", {}).items()
                if key and value
            }
            if isinstance(config.get("session_tts_speakers", {}), dict)
            else {}
        )
        cls._tts_speed = float(config.get("tts_speed", 1.0))
        cls._streaming_tts = bool(config.get("streaming_tts", True))
        cls._rule_prompt = str(config.get("rule_prompt", "") or "")
        cls._rule_prompt_url = str(config.get("rule_prompt_url", "") or "").strip()
        cls._rule_prompt_cache = None
        cls._rule_prompt_cache_ts = 0.0
        cls._rule_prompt_for_skill = str(config.get("rule_prompt_for_skill", "") or "")

        if cls._enabled:
            logger.info(
                f"[OpenAI] Enabled, base_url={cls._base_url}, model={cls._model}"
            )

    @classmethod
    def _optional_float(cls, value) -> float | None:
        if value is None or value == "":
            return None
        return float(value)

    @classmethod
    def _optional_int(cls, value) -> int | None:
        if value is None or value == "":
            return None
        return int(value)

    @classmethod
    async def get_rule_prompt(cls) -> str:
        """Fetch live voice rule prompt from rule_prompt_url (cached briefly), falling back to config rule_prompt."""
        url = cls._rule_prompt_url
        if not url:
            return cls._rule_prompt

        now = time.monotonic()
        if (
            cls._rule_prompt_cache is not None
            and (now - cls._rule_prompt_cache_ts) < cls._rule_prompt_cache_ttl
        ):
            return cls._rule_prompt_cache

        try:
            timeout = aiohttp.ClientTimeout(total=1.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, dict) and "content" in data:
                            content = str(data.get("content") or "").strip()
                            cls._rule_prompt_cache = content
                            cls._rule_prompt_cache_ts = now
                            cls._rule_prompt = content
                            logger.debug(
                                f"[OpenAI] Loaded live voice rule prompt ({len(content)} chars) from {url}"
                            )
                            return content
                    logger.warning(
                        f"[OpenAI] Failed to load voice rule prompt from {url}: HTTP {resp.status}"
                    )
        except Exception as exc:
            logger.warning(f"[OpenAI] Voice rule prompt fetch failed ({url}): {exc}")

        return cls._rule_prompt_cache if cls._rule_prompt_cache is not None else cls._rule_prompt

    @classmethod
    async def connect(cls) -> bool:
        """No-op connect hook for parity with WebSocket backends."""
        if not cls._initialized:
            cls.initialize_from_config()
        return cls._enabled

    @classmethod
    async def close(cls):
        """Cancel pending response waiters."""
        for waiter in list(cls._response_events.values()):
            if not waiter.done():
                waiter.cancel()
        cls._response_events.clear()
        cls._response_texts.clear()
        cls._response_tts_speakers.clear()

    @classmethod
    def is_connected(cls) -> bool:
        return cls.is_enabled()

    @classmethod
    def is_enabled(cls) -> bool:
        if not cls._initialized:
            cls.initialize_from_config()
        return cls._enabled

    @classmethod
    def set_session_key(cls, session_key: str):
        logger.info(
            f"[OpenAI] Session key updated: {cls._session_key!r} -> {session_key!r}"
        )
        cls._session_key = session_key

    @classmethod
    def reset_session(cls, session_key: str | None = None):
        key = session_key or cls._session_key
        cls._sessions.pop(key, None)
        cls._ws_sessions.pop(key, None)
        cls._ws_last_activity.pop(key, None)

    @classmethod
    def _resolve_ws_session_id(cls, session_key: str) -> str:
        now = time.monotonic()
        session_id = cls._ws_sessions.get(session_key)
        last_ts = cls._ws_last_activity.get(session_key)
        if (
            session_id
            and cls._session_idle_timeout > 0
            and last_ts is not None
            and (now - last_ts) > cls._session_idle_timeout
        ):
            logger.debug(
                f"[OpenAI] Session {session_id} idle for {int(now - last_ts)}s "
                f"(> {int(cls._session_idle_timeout)}s), starting a new voice session"
            )
            session_id = None
        if not session_id:
            session_id = f"voice-{uuid.uuid4().hex}"
            cls._ws_sessions[session_key] = session_id
        cls._ws_last_activity[session_key] = now
        return session_id

    @classmethod
    def get_tts_speaker_for_session_key(cls, session_key: str | None = None) -> str | None:
        target_session_key = session_key or cls._session_key
        return cls._session_tts_speakers.get(target_session_key) or cls._tts_speaker

    @classmethod
    def _resolve_tts_provider(cls, tts_speaker: str | None) -> str:
        """Resolve an explicit provider while preserving the legacy speaker rule."""
        from core.services.tts.router import TTSRouter

        return TTSRouter.resolve_provider(cls._tts_provider, tts_speaker)

    @classmethod
    async def send(cls, text: str, wait_response: bool = False) -> str | None:
        run_id = await cls._send_and_track(text)
        if run_id is None:
            return None
        if not wait_response:
            asyncio.create_task(cls._wait_response(run_id))
            return run_id
        try:
            return await cls._wait_response(run_id)
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def send_and_play_reply(cls, text: str, wait_response: bool = False) -> str | None:
        run_id = await cls._send_and_track(text)
        if run_id is None:
            return None
        if not wait_response:
            asyncio.create_task(cls._wait_and_play_response(run_id))
            return run_id
        try:
            response_text = await cls._wait_response(run_id)
            if response_text:
                await cls._play_response_with_tts(
                    response_text,
                    tts_speaker=cls._response_tts_speakers.get(run_id),
                )
            return response_text
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def _send_and_track(cls, text: str) -> str | None:
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[OpenAI] send called but backend is disabled")
            return None

        run_id = str(uuid.uuid4())
        loop = asyncio.get_running_loop()
        cls._response_events[run_id] = loop.create_future()
        cls._response_texts[run_id] = ""
        cls._response_tts_speakers[run_id] = cls.get_tts_speaker_for_session_key()
        logger.user_speech(text, module=f"OpenAI({cls._session_key})")
        asyncio.create_task(cls._run_chat_completion(run_id, text))
        return run_id

    @classmethod
    async def _wait_response(cls, run_id: str) -> str | None:
        event = cls._response_events.get(run_id)
        if not event:
            logger.warning(f"[OpenAI] No event found for run {run_id}")
            return None
        try:
            await asyncio.wait_for(event, timeout=cls._timeout)
            return cls._response_texts.pop(run_id, "") or None
        except asyncio.TimeoutError:
            logger.warning(f"[OpenAI] Timeout waiting for response (runId: {run_id})")
            return None
        finally:
            cls._response_events.pop(run_id, None)
            cls._response_texts.pop(run_id, None)

    @classmethod
    async def _run_chat_completion(cls, run_id: str, text: str):
        try:
            response_text = await cls._request_chat_completion(text)
            if response_text:
                cls._response_texts[run_id] = response_text
                logger.ai_response(response_text, module=f"OpenAI({cls._session_key})")
        except Exception as exc:
            cls.last_error = f"{type(exc).__name__}: {exc}"
            logger.error(f"[OpenAI] Chat completion failed: {cls.last_error}")
        finally:
            waiter = cls._response_events.get(run_id)
            if waiter and not waiter.done():
                waiter.get_loop().call_soon_threadsafe(waiter.set_result, None)

    @classmethod
    async def _request_chat_completion(cls, text: str) -> str | None:
        session_key = cls._session_key
        history = cls._sessions.setdefault(session_key, [])
        if cls._transport == "zeroclaw":
            response_text = await cls._request_zeroclaw(text, session_key)
        elif cls._transport == "picoclaw":
            response_text = await cls._request_picoclaw(text, session_key)
        else:
            response_text = await cls._request_openai_http(history, text)
        if response_text:
            cls._append_history(history, text, response_text)
            append_turn(
                session_key=session_key,
                user_text=text,
                assistant_text=response_text,
                model=cls._model,
                rule_prompt=cls._rule_prompt,
            )
        return response_text

    @classmethod
    async def _request_openai_http(cls, history: list[dict[str, str]], text: str) -> str | None:
        messages = cls._build_messages(history, text)
        payload: dict[str, Any] = {
            "model": cls._model,
            "messages": messages,
            "stream": False,
            **cls._extra_body,
        }
        if cls._temperature is not None:
            payload["temperature"] = cls._temperature
        if cls._max_tokens is not None:
            payload["max_tokens"] = cls._max_tokens

        headers = cls._headers()

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=cls._timeout)
        ) as session:
            async with session.post(
                cls._chat_completions_url(),
                json=payload,
                headers=headers,
            ) as response:
                body = await response.json(content_type=None)
                if response.status >= 400:
                    message = body.get("error", body) if isinstance(body, dict) else body
                    raise RuntimeError(f"HTTP {response.status}: {message}")

        return cls._extract_response_text(body)

    @classmethod
    def supports_streaming_tts(cls) -> bool:
        """Whether the active backend supports sentence-by-sentence streaming TTS."""
        if not cls._initialized:
            cls.initialize_from_config()
        return cls._enabled and cls._transport == "picoclaw" and cls._streaming_tts

    @classmethod
    async def stream_picoclaw_chat(
        cls,
        text: str,
        sentence_queue: "asyncio.Queue[str | None]",
    ) -> str | None:
        """Stream a PicoClaw turn, pushing speakable sentences into sentence_queue."""
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[OpenAI] stream_picoclaw_chat called but backend is disabled")
            await sentence_queue.put(None)
            return None

        session_key = cls._session_key
        history = cls._sessions.setdefault(session_key, [])
        logger.user_speech(text, module=f"OpenAI({session_key})")

        buf = ""

        def _on_delta(delta: str) -> None:
            nonlocal buf
            buf += delta
            ready, buf = extract_ready_sentences(buf)
            for sentence in ready:
                sentence_queue.put_nowait(sentence)

        response_text: str | None = None
        try:
            response_text = await cls._request_picoclaw(
                text, session_key, on_text_delta=_on_delta
            )
            tail = buf.strip()
            if tail:
                sentence_queue.put_nowait(tail)
                buf = ""
            if response_text:
                logger.ai_response(response_text, module=f"OpenAI({session_key})")
                cls._append_history(history, text, response_text)
                append_turn(
                    session_key=session_key,
                    user_text=text,
                    assistant_text=response_text,
                    model=cls._model,
                    rule_prompt=cls._rule_prompt,
                )
            return response_text
        except Exception as exc:
            cls.last_error = f"{type(exc).__name__}: {exc}"
            logger.error(f"[OpenAI] Streaming PicoClaw chat failed: {cls.last_error}")
            return None
        finally:
            await sentence_queue.put(None)

    @classmethod
    async def _request_picoclaw(
        cls,
        text: str,
        session_key: str,
        *,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> str:
        url = cls._base_url
        headers = cls._headers()
        lock = cls._ws_locks.setdefault(session_key, asyncio.Lock())
        async with asyncio.timeout(cls._timeout), lock:
            session_id = cls._resolve_ws_session_id(session_key)
            try:
                logger.debug(f"[PicoClaw] Sending message to session {session_id}")
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(
                        url, headers=headers, params={"session_id": session_id}
                    ) as socket:
                        await socket.send_json(
                            {
                                "type": "message.send",
                                "id": uuid.uuid4().hex,
                                "payload": {"content": text},
                            }
                        )
                        active_msg_id: str | None = None
                        latest_content = ""
                        emitted_len = 0
                        is_streaming_msg = False

                        async for event in socket:
                            if event.type == aiohttp.WSMsgType.ERROR:
                                raise RuntimeError("PicoClaw WebSocket failed") from socket.exception()
                            if event.type != aiohttp.WSMsgType.TEXT:
                                continue
                            message = event.json()
                            payload = message.get("payload") or {}
                            kind = message.get("type")
                            if kind == "error":
                                raise RuntimeError(
                                    payload.get("message") or "PicoClaw request failed"
                                )
                            if message.get("session_id") != session_id:
                                continue
                            if kind == "message.delete":
                                deleted_id = payload.get("message_id")
                                if active_msg_id is None or not deleted_id or deleted_id == active_msg_id:
                                    active_msg_id = None
                                    latest_content = ""
                                    emitted_len = 0
                                    is_streaming_msg = False
                                continue
                            if kind not in ("message.create", "message.update"):
                                continue
                            if (
                                payload.get("kind")
                                or payload.get("thought")
                                or payload.get("placeholder")
                            ):
                                continue

                            msg_id = payload.get("message_id")
                            if kind == "message.update" and active_msg_id and msg_id and msg_id != active_msg_id:
                                continue
                            if kind == "message.create" and msg_id and msg_id != active_msg_id:
                                active_msg_id = msg_id
                                latest_content = ""
                                emitted_len = 0
                                is_streaming_msg = False
                            elif msg_id and active_msg_id is None:
                                active_msg_id = msg_id

                            content = payload.get("content")
                            if isinstance(content, str):
                                if on_text_delta is not None and len(content) > emitted_len:
                                    if emitted_len == 0 or content.startswith(latest_content):
                                        on_text_delta(content[emitted_len:])
                                        emitted_len = len(content)
                                latest_content = content

                            streaming_flag = payload.get("streaming")
                            final_flag = payload.get("final")

                            if streaming_flag is True and final_flag is not True:
                                is_streaming_msg = True
                                continue

                            if final_flag is True:
                                cls._ws_last_activity[session_key] = time.monotonic()
                                return latest_content.strip()

                            # Legacy / non-streaming single message.create frame.
                            if kind == "message.create" and streaming_flag is not True:
                                if latest_content.strip():
                                    cls._ws_last_activity[session_key] = time.monotonic()
                                    return latest_content.strip()

                        if is_streaming_msg and latest_content.strip():
                            cls._ws_last_activity[session_key] = time.monotonic()
                            return latest_content.strip()
                raise RuntimeError("PicoClaw closed the connection before replying")
            except (Exception, asyncio.CancelledError):
                # A timed-out reply may still be in flight. Use a new session on retry.
                if cls._ws_sessions.get(session_key) == session_id:
                    cls._ws_sessions.pop(session_key, None)
                    cls._ws_last_activity.pop(session_key, None)
                raise

    @classmethod
    async def _request_zeroclaw(cls, text: str, session_key: str) -> str:
        url = cls._base_url
        headers = cls._headers()
        lock = cls._ws_locks.setdefault(session_key, asyncio.Lock())
        async with asyncio.timeout(cls._timeout), lock:
            session_id = cls._resolve_ws_session_id(session_key)
            params = {"session_id": session_id, "name": "爱丽丝音箱"}
            try:
                logger.debug(f"[ZeroClaw] Sending message to session {session_id}")
                async with aiohttp.ClientSession() as client:
                    async with client.ws_connect(url, headers=headers, params=params, protocols=("zeroclaw.v1",)) as socket:
                        await socket.send_json({"type": "message", "content": text})
                        async for event in socket:
                            if event.type == aiohttp.WSMsgType.ERROR:
                                raise RuntimeError("ZeroClaw WebSocket failed") from socket.exception()
                            if event.type != aiohttp.WSMsgType.TEXT:
                                continue
                            message = event.json()
                            kind = message.get("type")
                            if kind == "error":
                                raise RuntimeError(message.get("message") or message.get("content") or "ZeroClaw request failed")
                            if kind == "done":
                                reply = message.get("full_response")
                                if isinstance(reply, str) and reply.strip():
                                    cls._ws_last_activity[session_key] = time.monotonic()
                                    return reply.strip()
                                raise RuntimeError("ZeroClaw returned an empty reply")
                raise RuntimeError("ZeroClaw closed the connection before replying")
            except (Exception, asyncio.CancelledError):
                if cls._ws_sessions.get(session_key) == session_id:
                    cls._ws_sessions.pop(session_key, None)
                    cls._ws_last_activity.pop(session_key, None)
                raise

    @classmethod
    def _headers(cls) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if cls._api_key:
            headers["Authorization"] = f"Bearer {cls._api_key}"
        # Scope server-side long-term memory to this session (e.g. Hermes'
        # X-Hermes-Session-Key). chat/completions stays stateless — the
        # messages array is still the source of turn history — so this does
        # not duplicate context.
        if cls._session_header and cls._session_key:
            headers[cls._session_header] = cls._session_key
        return headers

    @classmethod
    def _chat_completions_url(cls) -> str:
        if cls._base_url.endswith("/chat/completions"):
            return cls._base_url
        return cls._base_url.rstrip("/") + "/chat/completions"

    @classmethod
    def _build_messages(cls, history: list[dict[str, str]], text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if cls._system_prompt:
            messages.append({"role": "system", "content": cls._system_prompt})
        messages.extend(history[-cls._history_max_messages :] if cls._history_max_messages else [])
        messages.append({"role": "user", "content": text})
        return messages

    @classmethod
    def _append_history(cls, history: list[dict[str, str]], text: str, response_text: str):
        if cls._history_max_messages <= 0:
            return
        history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": response_text},
            ]
        )
        if len(history) > cls._history_max_messages:
            del history[: len(history) - cls._history_max_messages]

    @classmethod
    def _extract_response_text(cls, body: Any) -> str | None:
        if not isinstance(body, dict):
            return None
        choices = body.get("choices")
        if not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict):
            return None
        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                return "".join(parts).strip() or None
        text = first.get("text")
        return text.strip() if isinstance(text, str) else None

    @classmethod
    async def _wait_and_play_response(cls, run_id: str):
        try:
            response_text = await cls._wait_response(run_id)
            if response_text:
                await cls._play_response_with_tts(
                    response_text,
                    tts_speaker=cls._response_tts_speakers.get(run_id),
                )
            else:
                logger.warning(f"[OpenAI] No response text received for run {run_id}")
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def _play_response_with_tts(
        cls,
        text: str,
        tts_speaker: str | None = None,
        playback_token: int | None = None,
    ):
        """Synthesize text and play it through the speaker."""
        from core.services.tts.router import TTSRouter

        resolved_tts_speaker = tts_speaker or cls.get_tts_speaker_for_session_key()
        await TTSRouter.play(
            text,
            configured_provider=cls._tts_provider,
            tts_speaker=resolved_tts_speaker,
            tts_speed=cls._tts_speed,
            playback_token=playback_token,
            log_prefix="OpenAI",
        )

    @classmethod
    async def _play_openai_compatible_tts(
        cls,
        text: str,
        tts_speaker: str | None = None,
        provider: str = "openai",
    ):
        """Compatibility wrapper for the shared TTS router."""
        from core.services.tts.router import TTSRouter

        await TTSRouter.play(
            text,
            configured_provider=provider,
            tts_speaker=tts_speaker,
            tts_speed=cls._tts_speed,
            log_prefix="OpenAI",
        )
