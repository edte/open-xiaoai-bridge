import asyncio
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Minimal stubs for native/optional dependencies when running outside chroot.
if "open_xiaoai_server" not in sys.modules:
    sys.modules["open_xiaoai_server"] = types.SimpleNamespace(
        start_recording=AsyncMock(),
        stop_recording=AsyncMock(),
        stop_playing=AsyncMock(),
        stop_tts_playback=lambda *_a, **_kw: None,
        begin_playback_session=lambda: 1,
    )
if "numpy" not in sys.modules:
    class _FakeArray(list):
        @property
        def size(self):
            return len(self)

        def tobytes(self):
            return self._raw

    def _frombuffer(data, dtype=None):
        arr = _FakeArray([1] if data else [])
        arr._raw = bytes(data)
        return arr

    sys.modules["numpy"] = types.SimpleNamespace(
        int16="int16",
        float32="float32",
        frombuffer=_frombuffer,
        clip=lambda a, _lo, _hi: a,
    )


class AudioWatchdogTest(unittest.TestCase):
    def setUp(self):
        self.xiaoai_mod = importlib.import_module("core.xiaoai")
        self.XiaoAI = self.xiaoai_mod.XiaoAI
        self.XiaoAI._last_input_data_at = None
        self.XiaoAI._speaker_seen_at = None
        self.XiaoAI._recording_paused = False
        self.XiaoAI._recording_resumed_at = None
        self.XiaoAI._recording_recovery_count = 0
        self.XiaoAI._last_recovery_attempt_at = None
        self.XiaoAI._recovery_backoff_sec = self.XiaoAI._AUDIO_STALL_THRESHOLD

    def test_healthy_audio_flow_does_not_trigger_recovery(self):
        start_rec = AsyncMock()
        with (
            patch.object(self.xiaoai_mod.open_xiaoai_server, "start_recording", start_rec, create=True),
            patch.object(self.xiaoai_mod, "get_kws", return_value=types.SimpleNamespace(paused=False)),
        ):
            self.XiaoAI.on_input_data(b"\x01\x00" * 16)
            recovered = asyncio.run(self.XiaoAI.check_and_recover_audio_input())
            health = self.XiaoAI.get_audio_input_health()

        self.assertFalse(recovered)
        start_rec.assert_not_awaited()
        self.assertTrue(health["audio_input_active"])
        self.assertEqual(health["recording_recovery_count"], 0)
        self.assertFalse(health["recording_paused"])
        self.assertFalse(health["kws_paused"])

    def test_stalled_audio_triggers_recovery_with_backoff_and_resets_on_resume(self):
        start_rec = AsyncMock()
        fake_now = [100.0]

        def _monotonic():
            return fake_now[0]

        with (
            patch.object(self.xiaoai_mod.time, "monotonic", side_effect=_monotonic),
            patch.object(self.xiaoai_mod.open_xiaoai_server, "start_recording", start_rec, create=True),
            patch.object(self.xiaoai_mod, "get_kws", return_value=types.SimpleNamespace(paused=False)),
        ):
            self.XiaoAI.on_input_data(b"\x01\x00" * 16)

            # Advance 25s -> exceeds 20s threshold, should recover once
            fake_now[0] = 125.0
            self.assertTrue(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))
            self.assertEqual(start_rec.await_count, 1)
            self.assertEqual(self.XiaoAI._recording_recovery_count, 1)

            # 15s later -> still inside 40s backoff window, should NOT spam speaker
            fake_now[0] = 140.0
            self.assertFalse(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))
            self.assertEqual(start_rec.await_count, 1)

            # 41s after first attempt -> backoff elapsed, retry once more
            fake_now[0] = 166.0
            self.assertTrue(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))
            self.assertEqual(start_rec.await_count, 2)
            self.assertEqual(self.XiaoAI._recording_recovery_count, 2)

            # Audio resumes -> backoff resets back to base threshold
            fake_now[0] = 167.0
            self.XiaoAI.on_input_data(b"\x02\x00" * 16)
            self.assertEqual(self.XiaoAI._recovery_backoff_sec, self.XiaoAI._AUDIO_STALL_THRESHOLD)
            self.assertTrue(self.XiaoAI.get_audio_input_health()["audio_input_active"])

    def test_paused_recording_or_kws_skips_recovery_and_unmute_gets_grace_window(self):
        start_rec = AsyncMock()
        fake_now = [100.0]

        with (
            patch.object(self.xiaoai_mod.time, "monotonic", side_effect=lambda: fake_now[0]),
            patch.object(self.xiaoai_mod.open_xiaoai_server, "start_recording", start_rec, create=True),
            patch.object(self.xiaoai_mod, "get_kws", return_value=types.SimpleNamespace(paused=False)),
        ):
            self.XiaoAI.on_input_data(b"\x01\x00" * 16)
            self.XiaoAI.set_recording_paused(True)
            fake_now[0] = 140.0
            self.assertFalse(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))

            # Unmute after 40s TTS: fresh grace window prevents immediate false recovery
            self.XiaoAI.set_recording_paused(False)
            fake_now[0] = 141.0
            self.assertFalse(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))
            start_rec.assert_not_awaited()

        # Also skip when KWS is paused (active conversation)
        with (
            patch.object(self.xiaoai_mod.time, "monotonic", side_effect=lambda: 200.0),
            patch.object(self.xiaoai_mod.open_xiaoai_server, "start_recording", start_rec, create=True),
            patch.object(self.xiaoai_mod, "get_kws", return_value=types.SimpleNamespace(paused=True)),
        ):
            self.assertFalse(asyncio.run(self.XiaoAI.check_and_recover_audio_input()))
            start_rec.assert_not_awaited()


class ConversationRecordingCleanupTest(unittest.TestCase):
    def test_conversation_loop_resumes_recording_on_exception(self):
        ext_mod = importlib.import_module("core.external_conversation")
        xiaoai_mod = importlib.import_module("core.xiaoai")

        class _DummyController(ext_mod.ExternalConversationController):
            MANAGER = types.SimpleNamespace(_session_key="agent:test")

        ctrl = _DummyController()
        ctrl.active = True

        stop_rec = AsyncMock()
        start_rec = AsyncMock()

        async def _boom():
            raise RuntimeError("wakeup sound failed")

        with (
            patch.object(ext_mod.open_xiaoai_server, "stop_recording", stop_rec, create=True),
            patch.object(ext_mod.open_xiaoai_server, "start_recording", start_rec, create=True),
            patch.object(ctrl, "_play_wakeup_sound", side_effect=_boom),
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(ctrl._conversation_loop())

        stop_rec.assert_awaited_once()
        start_rec.assert_awaited_once()
        self.assertFalse(ctrl._recording_stopped)
        self.assertFalse(xiaoai_mod.XiaoAI._recording_paused)


if __name__ == "__main__":
    unittest.main()
