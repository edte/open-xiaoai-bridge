import asyncio
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Provide minimal stubs for native/optional runtime dependencies if absent locally.
sys.modules.setdefault("open_xiaoai_server", types.SimpleNamespace())
if "aiohttp" not in sys.modules:
    class _WSMsgType:
        TEXT = 1
        ERROR = 2
        CLOSED = 3

    sys.modules["aiohttp"] = types.SimpleNamespace(
        ClientSession=object,
        ClientTimeout=lambda **kwargs: kwargs,
        WSMsgType=_WSMsgType,
    )
sys.modules.setdefault("requests", types.SimpleNamespace(Session=object, post=None, get=None))


class RuntimeSettingsOverlayTest(unittest.TestCase):
    def setUp(self):
        self.cfg_mod = importlib.import_module("core.utils.config")

    def test_allowlisted_keys_merge_and_preserve_callables(self):
        def _hook():
            return "ok"

        base = {
            "wakeup": {
                "keywords": ["爱丽丝"],
                "timeout": 20,
                "before_wakeup": _hook,
            },
            "openai": {
                "api_key": "secret-token",
                "base_url": "ws://127.0.0.1:18790/pico/ws",
                "tts_speaker": "old_voice",
                "tts_speed": 1.0,
            },
            "tts": {
                "doubao_v3": {
                    "api_key": "tts-secret",
                    "default_speaker": "old_v3",
                }
            },
            "asr": {
                "doubao": {
                    "app_key": "asr-app",
                    "access_key": "asr-secret",
                    "poll_interval": 0.2,
                }
            },
        }
        overlay = {
            "wakeup": {
                "keywords": ["爱丽丝", "小爱丽丝"],
                "timeout": 25,
                "before_wakeup": "evil",
            },
            "openai": {
                "tts_speaker": "new_voice",
                "tts_speed": 1.15,
                "api_key": "hijacked",
                "base_url": "ws://evil.example/ws",
            },
            "tts": {
                "doubao_v3": {
                    "api_key": "hijacked-tts",
                    "default_speaker": "new_v3",
                    "instructions": ["语气轻快"],
                }
            },
            "asr": {
                "doubao": {
                    "access_key": "hijacked-asr",
                    "poll_interval": 0.15,
                }
            },
            "mijia": {"token": "evil"},
        }

        merged = self.cfg_mod.apply_runtime_settings_overlay(base, overlay)

        # Allowlisted changes applied
        self.assertEqual(merged["wakeup"]["keywords"], ["爱丽丝", "小爱丽丝"])
        self.assertEqual(merged["wakeup"]["timeout"], 25)
        self.assertEqual(merged["openai"]["tts_speaker"], "new_voice")
        self.assertEqual(merged["openai"]["tts_speed"], 1.15)
        self.assertEqual(merged["tts"]["doubao_v3"]["default_speaker"], "new_v3")
        self.assertEqual(merged["tts"]["doubao_v3"]["instructions"], ["语气轻快"])
        self.assertEqual(merged["asr"]["doubao"]["poll_interval"], 0.15)

        # Secrets, hooks, and non-allowlisted sections strictly protected
        self.assertIs(merged["wakeup"]["before_wakeup"], _hook)
        self.assertEqual(merged["openai"]["api_key"], "secret-token")
        self.assertEqual(merged["openai"]["base_url"], "ws://127.0.0.1:18790/pico/ws")
        self.assertEqual(merged["tts"]["doubao_v3"]["api_key"], "tts-secret")
        self.assertEqual(merged["asr"]["doubao"]["access_key"], "asr-secret")
        self.assertNotIn("mijia", merged)

        # Base config was NOT mutated in place
        self.assertEqual(base["openai"]["tts_speaker"], "old_voice")
        self.assertEqual(base["wakeup"]["timeout"], 20)

    def test_load_runtime_settings_handles_missing_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            self.assertEqual(self.cfg_mod.load_runtime_settings_file(missing), {})

            bad = Path(tmp) / "bad.json"
            bad.write_text("{invalid json", encoding="utf-8")
            self.assertEqual(self.cfg_mod.load_runtime_settings_file(bad), {})

            good = Path(tmp) / "good.json"
            good.write_text(json.dumps({"openai": {"tts_speed": 1.1}}), encoding="utf-8")
            self.assertEqual(
                self.cfg_mod.load_runtime_settings_file(good),
                {"openai": {"tts_speed": 1.1}},
            )


class SentenceSplitterTest(unittest.TestCase):
    def setUp(self):
        self.openai_mod = importlib.import_module("core.openai")

    def test_splits_chinese_sentences_and_keeps_decimals(self):
        ready, rem = self.openai_mod.extract_ready_sentences(
            "客厅现在24.5度，湿度50%。已经帮你把空调调到26度了！晚安"
        )
        self.assertEqual(
            ready,
            ["客厅现在24.5度，湿度50%。", "已经帮你把空调调到26度了！"],
        )
        self.assertEqual(rem, "晚安")

    def test_waits_past_tiny_fragment(self):
        ready, rem = self.openai_mod.extract_ready_sentences("嗯。好的，正在帮你查询温度。")
        self.assertEqual(ready, ["嗯。好的，正在帮你查询温度。"])
        self.assertEqual(rem, "")

    def test_splits_very_long_clause_on_soft_comma(self):
        long_text = (
            "今天北京白天晴转多云，最高气温二十六度，风力三级左右，出门记得带件薄外套免得晚上着凉"
        )
        ready, rem = self.openai_mod.extract_ready_sentences(long_text, max_clause_chars=30)
        self.assertTrue(len(ready) >= 1)
        self.assertTrue(ready[0].endswith("，"))
        self.assertEqual("".join(ready) + rem, long_text)


class PicoClawStreamingProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.openai_mod = importlib.import_module("core.openai")
        self.mgr = self.openai_mod.OpenAIManager
        self.mgr._base_url = "ws://127.0.0.1:18790/pico/ws"
        self.mgr._api_key = "test"
        self.mgr._timeout = 10
        self.mgr._ws_sessions.clear()
        self.mgr._ws_last_activity.clear()
        self.mgr._ws_locks.clear()

    def _make_fake_session(self, frames: list[dict]):
        aiohttp_mod = self.openai_mod.aiohttp
        text_type = aiohttp_mod.WSMsgType.TEXT

        class _FakeEvent:
            def __init__(self, data):
                self.type = text_type
                self._data = data

            def json(self):
                return self._data

        class _FakeSocket:
            def __init__(self, session_id):
                self._session_id = session_id
                self.sent = []

            async def send_json(self, data):
                self.sent.append(data)

            def __aiter__(self):
                async def _gen():
                    for frame in frames:
                        enriched = dict(frame)
                        enriched.setdefault("session_id", self._session_id)
                        yield _FakeEvent(enriched)
                return _gen()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _FakeClientSession:
            def ws_connect(self, url, headers=None, params=None):
                return _FakeSocket(params["session_id"])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        return _FakeClientSession

    async def test_streaming_frames_emit_incremental_deltas_and_skip_tools(self):
        frames = [
            {"type": "message.create", "payload": {"kind": "tool_calls", "content": ""}},
            {"type": "message.create", "payload": {"kind": "thought", "content": "thinking..."}},
            {
                "type": "message.create",
                "payload": {"message_id": "m1", "content": "客厅现在24度。", "streaming": True, "final": False},
            },
            {
                "type": "message.update",
                "payload": {"message_id": "m1", "content": "客厅现在24度。湿度比较舒服。", "streaming": True, "final": False},
            },
            {
                "type": "message.update",
                "payload": {"message_id": "m1", "content": "客厅现在24度。湿度比较舒服。", "streaming": False, "final": True},
            },
        ]
        deltas: list[str] = []
        fake_cls = self._make_fake_session(frames)
        with patch.object(self.openai_mod.aiohttp, "ClientSession", fake_cls):
            result = await self.mgr._request_picoclaw(
                "客厅多少度",
                "agent:alice:voice",
                on_text_delta=deltas.append,
            )

        self.assertEqual(result, "客厅现在24度。湿度比较舒服。")
        self.assertEqual(deltas, ["客厅现在24度。", "湿度比较舒服。"])

    async def test_legacy_non_streaming_create_still_works(self):
        frames = [
            {
                "type": "message.create",
                "payload": {"message_id": "m2", "content": "已关灯。"},
            },
        ]
        deltas: list[str] = []
        fake_cls = self._make_fake_session(frames)
        with patch.object(self.openai_mod.aiohttp, "ClientSession", fake_cls):
            result = await self.mgr._request_picoclaw(
                "关灯",
                "agent:alice:voice",
                on_text_delta=deltas.append,
            )

        self.assertEqual(result, "已关灯。")
        self.assertEqual(deltas, ["已关灯。"])

    async def test_streaming_cancel_via_message_delete_then_new_message(self):
        frames = [
            {
                "type": "message.create",
                "payload": {"message_id": "m1", "content": "我查一下", "streaming": True, "final": False},
            },
            {
                "type": "message.delete",
                "payload": {"message_id": "m1"},
            },
            {
                "type": "message.create",
                "payload": {"message_id": "m2", "content": "搜了一圈。", "streaming": True, "final": False},
            },
            {
                "type": "message.update",
                "payload": {"message_id": "m2", "content": "搜了一圈。还没出通知。", "streaming": False, "final": True},
            },
        ]
        deltas: list[str] = []
        fake_cls = self._make_fake_session(frames)
        with patch.object(self.openai_mod.aiohttp, "ClientSession", fake_cls):
            result = await self.mgr._request_picoclaw(
                "春节咋放假",
                "agent:alice:voice",
                on_text_delta=deltas.append,
            )

        self.assertEqual(result, "搜了一圈。还没出通知。")
        self.assertEqual(deltas, ["我查一下", "搜了一圈。", "还没出通知。"])

    async def test_streaming_new_message_create_switches_active_msg_id(self):
        frames = [
            {
                "type": "message.create",
                "payload": {"message_id": "m1", "content": "我查一下", "streaming": True, "final": False},
            },
            {
                "type": "message.create",
                "payload": {"message_id": "m2", "content": "查到了。", "streaming": True, "final": False},
            },
            {
                "type": "message.update",
                "payload": {"message_id": "m2", "content": "查到了。放七天。", "streaming": False, "final": True},
            },
        ]
        deltas: list[str] = []
        fake_cls = self._make_fake_session(frames)
        with patch.object(self.openai_mod.aiohttp, "ClientSession", fake_cls):
            result = await self.mgr._request_picoclaw(
                "春节咋放假",
                "agent:alice:voice",
                on_text_delta=deltas.append,
            )

        self.assertEqual(result, "查到了。放七天。")
        self.assertEqual(deltas, ["我查一下", "查到了。", "放七天。"])


class PipelinedTTSStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_doubao_v3_prefetches_next_sentence_during_playback(self):
        router_mod = importlib.import_module("core.services.tts.router")
        TTSRouter = router_mod.TTSRouter

        events: list[str] = []
        before_first_calls = 0

        class _FakeV3TTS:
            audio_format = "mp3"
            sample_rate = 24000

            async def synthesize(self, text: str) -> bytes:
                events.append(f"synth_start:{text}")
                await asyncio.sleep(0.01)
                events.append(f"synth_done:{text}")
                return f"audio:{text}".encode()

        async def _fake_play_bytes(audio: bytes, **_kwargs):
            label = audio.decode().split(":", 1)[1]
            events.append(f"play_start:{label}")
            # Yield long enough so sentence 2's prefetch task runs while sentence 1 plays!
            await asyncio.sleep(0.05)
            events.append(f"play_done:{label}")

        async def _before_first():
            nonlocal before_first_calls
            before_first_calls += 1

        q: asyncio.Queue[str | None] = asyncio.Queue()
        await q.put("第一句话。")
        await q.put("第二句话。")
        await q.put(None)

        fake_cfg = types.SimpleNamespace(get_app_config=lambda *_a, **_k: {})
        with (
            patch.object(router_mod.ConfigManager, "instance", return_value=fake_cfg),
            patch.object(router_mod.DoubaoV3TTS, "from_config", return_value=_FakeV3TTS()),
            patch.object(TTSRouter, "_play_audio_bytes", side_effect=_fake_play_bytes),
        ):
            played = await TTSRouter.play_sentence_stream(
                q,
                configured_provider="doubao_v3",
                tts_speaker="speaker-a",
                tts_speed=1.0,
                on_before_first_audio=_before_first,
            )

        self.assertEqual(played, 2)
        self.assertEqual(before_first_calls, 1)
        # Strict playback order preserved
        self.assertLess(events.index("play_done:第一句话。"), events.index("play_start:第二句话。"))
        # True pipelining: sentence 2 started synthesizing BEFORE sentence 1 finished playing!
        self.assertLess(events.index("synth_start:第二句话。"), events.index("play_done:第一句话。"))


class DoubaoASRKeepAliveTest(unittest.TestCase):
    def test_standard_mode_reuses_persistent_session(self):
        asr_mod = importlib.import_module("core.services.audio.asr.doubao")
        client = asr_mod._DoubaoASR()

        posted_urls: list[str] = []

        class _FakeResp:
            def __init__(self, status_code, headers, body):
                self.status_code = status_code
                self.headers = headers
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

        class _FakeSession:
            def post(self, url, headers=None, json=None, timeout=None):
                posted_urls.append(url)
                if "submit" in url:
                    return _FakeResp(200, {"X-Api-Status-Code": "20000000"}, {})
                return _FakeResp(
                    200,
                    {"X-Api-Status-Code": "20000000"},
                    {"result": {"text": "你好爱丽丝"}},
                )

        fake_session = _FakeSession()
        cfg = {
            "mode": "standard",
            "app_key": "k",
            "access_key": "s",
            "resource_id": "volc.seedasr.auc",
            "poll_interval": 0.01,
        }
        with (
            patch.object(client, "_get_session", return_value=fake_session),
            patch.object(client, "_cfg", side_effect=lambda k, d=None: cfg.get(k, d)),
            patch.object(asr_mod.time, "sleep", return_value=None),
        ):
            text = client.asr(b"\x00\x00" * 160, sample_rate=16000)

        self.assertEqual(text, "你好爱丽丝")
        self.assertEqual(
            posted_urls,
            [client.STANDARD_SUBMIT_URL, client.STANDARD_QUERY_URL],
        )


if __name__ == "__main__":
    unittest.main()
