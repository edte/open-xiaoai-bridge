"""Doubao (Volcengine) Seed-TTS 3.0 HTTP streaming client."""

import asyncio
import base64
import json
import time
import urllib.parse
import weakref
from collections.abc import Mapping
from typing import Any

import aiohttp

from core.utils.logger import logger


class DoubaoV3TTS:
    """Volcengine Seed-TTS 3.0 streaming synthesizer."""

    DEFAULT_BASE_URL = "https://voice.cn-beijing.volces.com/api/v3/text-to-speech"
    DEFAULT_MODEL_ID = "doubao-seed-tts-3.0"
    DEFAULT_LANGUAGE_CODE = "zh"
    DEFAULT_FORMAT = "mp3"
    DEFAULT_SAMPLE_RATE = 24000
    DEFAULT_BIT_RATE = 64000
    DEFAULT_TIMEOUT = 60.0

    # Persistent Keep-Alive aiohttp.ClientSession per running event loop to
    # avoid repeating TCP+TLS handshakes across consecutive sentences & turns.
    _shared_sessions: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, aiohttp.ClientSession]" = (
        weakref.WeakKeyDictionary()
    )

    @classmethod
    def _get_shared_session(cls) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        session = cls._shared_sessions.get(loop)
        if session is not None and not session.closed:
            return session
        connector = (
            aiohttp.TCPConnector(limit=8, keepalive_timeout=60)
            if hasattr(aiohttp, "TCPConnector")
            else None
        )
        session = aiohttp.ClientSession(connector=connector)
        cls._shared_sessions[loop] = session
        return session

    @classmethod
    async def close_shared_session(cls) -> None:
        loop = asyncio.get_running_loop()
        session = cls._shared_sessions.pop(loop, None)
        if session is not None and not session.closed:
            await session.close()

    def __init__(
        self,
        api_key: str,
        speaker: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model_id: str = DEFAULT_MODEL_ID,
        language_code: str = DEFAULT_LANGUAGE_CODE,
        audio_format: str = DEFAULT_FORMAT,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bit_rate: int = DEFAULT_BIT_RATE,
        speed: float = 1.0,
        instructions: list[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.api_key = str(api_key or "").strip()
        self.speaker = str(speaker or "").strip()
        if not self.api_key:
            raise ValueError("Missing tts.doubao_v3.api_key")
        if not self.speaker:
            raise ValueError("Missing speaker for Doubao V3 TTS")

        self.base_url = str(base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self.model_id = str(model_id or self.DEFAULT_MODEL_ID).strip()
        self.language_code = str(language_code or self.DEFAULT_LANGUAGE_CODE).strip()
        self.audio_format = str(audio_format or self.DEFAULT_FORMAT).strip().lower()
        self.sample_rate = int(sample_rate or self.DEFAULT_SAMPLE_RATE)
        self.bit_rate = int(bit_rate or self.DEFAULT_BIT_RATE)
        self.speed = float(speed)
        self.instructions = [str(x) for x in (instructions or []) if str(x).strip()]
        self.timeout = float(timeout)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None = None,
        *,
        speaker_override: str | None = None,
        speed_override: float | None = None,
    ) -> "DoubaoV3TTS":
        config = config if isinstance(config, Mapping) else {}
        speaker = speaker_override or config.get("default_speaker", "")
        speed = speed_override if speed_override is not None else config.get("speed", 1.0)
        return cls(
            api_key=config.get("api_key", ""),
            speaker=speaker,
            base_url=config.get("base_url", cls.DEFAULT_BASE_URL),
            model_id=config.get("model_id", cls.DEFAULT_MODEL_ID),
            language_code=config.get("language_code", cls.DEFAULT_LANGUAGE_CODE),
            audio_format=config.get("format", cls.DEFAULT_FORMAT),
            sample_rate=config.get("sample_rate", cls.DEFAULT_SAMPLE_RATE),
            bit_rate=config.get("bit_rate", cls.DEFAULT_BIT_RATE),
            speed=speed,
            instructions=config.get("instructions"),
            timeout=config.get("timeout", cls.DEFAULT_TIMEOUT),
        )

    @property
    def endpoint_url(self) -> str:
        encoded_voice = urllib.parse.quote(self.speaker, safe="")
        return f"{self.base_url}/{encoded_voice}/streaming"

    def _build_payload(self, text: str) -> dict[str, Any]:
        output_format: dict[str, Any] = {
            "format": self.audio_format,
            "sample_rate": self.sample_rate,
        }
        if self.audio_format != "pcm":
            output_format["bit_rate"] = self.bit_rate

        voice_settings: dict[str, Any] = {"speed": self.speed}
        if self.instructions:
            voice_settings["instructions"] = self.instructions

        return {
            "text": text,
            "model_id": self.model_id,
            "language_code": self.language_code,
            "output_format": output_format,
            "voice_settings": voice_settings,
            "enable_subtitle": False,
        }

    async def synthesize(self, text: str) -> bytes:
        text = str(text or "").strip()
        if not text:
            raise ValueError("text must be non-empty")

        t0 = time.monotonic()
        headers = {
            "X-Api-Key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = self._build_payload(text)
        logger.info(
            f"[DoubaoV3 TTS] Requesting speech: speaker={self.speaker}, "
            f"model={self.model_id}, lang={self.language_code}, "
            f"format={self.audio_format}, speed={self.speed}, text_len={len(text)}"
        )

        audio_parts: list[bytes] = []
        buf = bytearray()

        def _handle_line(raw_line: bytes) -> None:
            line = raw_line.strip()
            if not line:
                return
            event = json.loads(line.decode("utf-8"))
            ev_type = event.get("event")
            if ev_type == "audio" and event.get("audio"):
                audio_parts.append(base64.b64decode(event["audio"]))
            elif ev_type == "error":
                err = event.get("error", event)
                raise RuntimeError(f"DoubaoV3 TTS error: {err}")

        timeout = aiohttp.ClientTimeout(total=self.timeout)
        session = self._get_shared_session()
        async with session.post(
            self.endpoint_url, json=payload, headers=headers, timeout=timeout
        ) as resp:
            if resp.status < 200 or resp.status >= 300:
                detail = (await resp.text())[:500]
                raise RuntimeError(f"DoubaoV3 TTS HTTP {resp.status}: {detail}")

            async for chunk in resp.content.iter_any():
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        break
                    line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    _handle_line(line)

            if buf:
                _handle_line(bytes(buf))

        audio = b"".join(audio_parts)
        if not audio:
            raise RuntimeError("DoubaoV3 TTS returned empty audio")

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            f"[DoubaoV3 TTS] Synthesized {len(audio)} bytes in {elapsed_ms} ms "
            f"(speaker={self.speaker})"
        )
        return audio
