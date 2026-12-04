"""
HTTP API Server for XiaoZhi
Provides endpoints to play text/audio remotely
"""

import asyncio
import json
import os
import tempfile
from collections.abc import Coroutine
from functools import partial
from typing import Any

import open_xiaoai_server
from aiohttp import web
from core.ref import get_speaker, get_xiaoai
from core.services.tts.doubao import DoubaoTTS
from core.utils.config import ConfigManager
from core.utils.logger import logger
from core.utils.chat_history import list_dates, read_date

_dumps_utf8 = partial(json.dumps, ensure_ascii=False)


def _json_utf8(data: Any, status: int = 200) -> web.Response:
    return web.json_response(data, status=status, dumps=_dumps_utf8)


class APIServer:
    """HTTP API Server to control XiaoZhi speaker remotely"""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.config = ConfigManager.instance()
        self.app = web.Application()
        self.runner = None
        self.site = None
        self._setup_routes()

    def _setup_routes(self):
        """Setup API routes"""
        self.app.router.add_post("/api/play/text", self.handle_play_text)
        self.app.router.add_post("/api/play/url", self.handle_play_url)
        self.app.router.add_post("/api/play/file", self.handle_play_file)
        self.app.router.add_get("/api/status", self.handle_get_status)
        self.app.router.add_post("/api/wakeup", self.handle_wakeup)
        self.app.router.add_post("/api/interrupt", self.handle_stop)
        self.app.router.add_post("/api/xiaoai/ask", self.handle_xiaoai_ask)
        # Mijia endpoints
        self.app.router.add_get("/api/mijia/login", self.handle_mijia_login_page)
        self.app.router.add_post("/api/mijia/login/start", self.handle_mijia_login_start)
        self.app.router.add_get("/api/mijia/login/status", self.handle_mijia_login_status)
        self.app.router.add_get("/api/mijia/devices", self.handle_mijia_devices)
        self.app.router.add_post("/api/mijia/device/status", self.handle_mijia_device_status)
        self.app.router.add_post("/api/mijia/device/control", self.handle_mijia_device_control)
        self.app.router.add_post("/api/mijia/scene/run", self.handle_mijia_scene_run)
        self.app.router.add_get("/api/health", self.handle_health)
        self.app.router.add_get("/api/history", self.handle_history_api)
        # TTS endpoints
        self.app.router.add_post("/api/tts/doubao", self.handle_tts_doubao)
        self.app.router.add_post("/api/tts/doubao_v3", self.handle_tts_doubao_v3)
        self.app.router.add_get("/api/tts/doubao_voices", self.handle_tts_voices)

    def _create_background_task(
        self,
        coro: Coroutine[Any, Any, Any],
        name: str,
    ) -> asyncio.Task:
        """Create a background task and log any unhandled exception."""
        task = asyncio.create_task(coro)

        def _log_task_result(done_task: asyncio.Task):
            try:
                done_task.result()
            except Exception as exc:
                logger.error(f"[APIServer] Background task failed ({name}): {exc}")

        task.add_done_callback(_log_task_result)
        return task

    async def start(self):
        """Start the HTTP server"""
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        logger.info(f"[APIServer] HTTP server started at http://{self.host}:{self.port}")

    async def stop(self):
        """Stop the HTTP server"""
        if self.runner:
            await self.runner.cleanup()
            logger.info("[APIServer] HTTP server stopped")

    # ============ Handlers ============

    async def handle_play_text(self, request: web.Request) -> web.Response:
        """
        POST /api/play/text
        Play text via TTS

        Request body:
            {
                "text": "你好",           # required
                "blocking": false,        # optional, default false
                "timeout": 60000          # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Run in background to not block the response
            if blocking:
                result = await speaker.play(text=text, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                asyncio.create_task(speaker.play(text=text, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing text in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing text: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_url(self, request: web.Request) -> web.Response:
        """
        POST /api/play/url
        Play audio from URL

        Request body:
            {
                "url": "http://example.com/audio.mp3",  # required
                "blocking": false,                       # optional, default false
                "timeout": 60000                         # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            url = data.get("url")

            if not url:
                return web.json_response(
                    {"success": False, "error": "Missing required field: url"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            if blocking:
                result = await speaker.play(url=url, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                asyncio.create_task(speaker.play(url=url, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing URL in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing URL: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_file(self, request: web.Request) -> web.Response:
        """
        POST /api/play/file
        Upload and play audio file directly via audio buffer

        Request: multipart/form-data
            - file: audio file (required, mp3/wav/opus etc.)

        Query params:
            - blocking: true/false (optional, default false)
            - sample_rate: target sample rate in Hz (optional, default 24000, can be 48000, 44100, etc.)

        Response:
            {
                "success": true,
                "message": "File played"
            }
        """
        try:
            # Parse query params
            blocking = request.query.get("blocking", "false").lower() == "true"
            sample_rate = int(request.query.get("sample_rate", "24000"))

            reader = await request.multipart()

            # Get the file field
            field = await reader.next()
            if not field or field.name != "file":
                return web.json_response(
                    {"success": False, "error": "Missing required field: file"},
                    status=400
                )

            # Check filename
            filename = field.filename
            if not filename:
                return web.json_response(
                    {"success": False, "error": "No filename provided"},
                    status=400
                )

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            suffix = os.path.splitext(filename)[1] or ".mp3"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                total_size = 0
                while True:
                    chunk = await field.read_chunk(size=8192)
                    if not chunk:
                        break
                    temp_file.write(chunk)
                    total_size += len(chunk)
                temp_path = temp_file.name

            logger.info(f"[APIServer] Received file: {filename}, size: {total_size} bytes, blocking={blocking}, sample_rate={sample_rate}")
            logger.info(f"[APIServer] Saved upload to temp file: {temp_path}")

            async def play_audio():
                try:
                    success = await speaker.play_server_file(
                        temp_path,
                        blocking=True,
                        sample_rate=sample_rate,
                    )
                    if success:
                        logger.info(f"[APIServer] Finished playing: {filename}")
                    else:
                        logger.error(f"[APIServer] Error playing file: {filename}")
                    return success
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)

            if blocking:
                # Wait for playback to complete
                success = await play_audio()
                return web.json_response({
                    "success": success,
                    "message": f"Finished playing: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })
            else:
                # Run in background
                asyncio.create_task(play_audio())
                return web.json_response({
                    "success": True,
                    "message": f"Playing file: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })

        except Exception as e:
            logger.error(f"[APIServer] Error handling file upload: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_get_status(self, request: web.Request) -> web.Response:
        """
        GET /api/status
        Get current speaker status
        """
        try:
            speaker = get_speaker()

            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            status = await speaker.get_playing()

            return web.json_response({
                "success": True,
                "data": {
                    "status": status  # "playing", "paused", "idle"
                }
            })

        except Exception as e:
            logger.error(f"[APIServer] Error getting status: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_wakeup(self, request: web.Request) -> web.Response:
        """
        POST /api/wakeup
        Wake up the speaker

        Request body:
            {
                "silent": false   # optional, default false (audible wakeup)
            }
        """
        try:
            data = await request.json() if request.can_read_body else {}
            silent = data.get("silent", False)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            result = await speaker.wake_up(awake=True, silent=silent)
            return web.json_response({"success": result})

        except Exception as e:
            logger.error(f"[APIServer] Error waking up: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_stop(self, request: web.Request) -> web.Response:
        """
        POST /api/interrupt
        Interrupt current playback
        """
        try:
            speaker = get_speaker()
            xiaoai = get_xiaoai()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            await speaker.stop_device_audio()
            # 停止连续对话
            if xiaoai:
                xiaoai.stop_conversation()

            return web.json_response({"success": True})

        except Exception as e:
            logger.error(f"[APIServer] Error interrupting: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_xiaoai_ask(self, request: web.Request) -> web.Response:
        """
        POST /api/xiaoai/ask
        Forward a natural Chinese text command to the local XiaoAI assistant
        (e.g. Mi Home / Mijia device control), silently by default.

        Request body:
            {
                "text": "打开客厅灯",
                "silent": true
            }
        """
        try:
            data = await request.json()
            text = str(data.get("text") or "").strip()
            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400,
                )
            silent = bool(data.get("silent", True))

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503,
                )

            logger.info(f"[APIServer] XiaoAI ask: text={text!r}, silent={silent}")
            ok = await speaker.ask_xiaoai(text, silent=silent)
            logger.debug(f"[APIServer] XiaoAI ask result: ok={ok}, text={text!r}")
            if not ok:
                return _json_utf8(
                    {"success": False, "error": "XiaoAI command execution failed", "text": text, "silent": silent},
                    status=502,
                )
            return _json_utf8({"success": True, "text": text, "silent": silent})
        except Exception as exc:
            logger.error(f"[APIServer] XiaoAI ask failed: {type(exc).__name__}: {exc}")
            return _json_utf8({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_login_page(self, request: web.Request) -> web.Response:
        """GET /api/mijia/login — browser page to scan Mi Home QR code."""
        html = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>米家扫码登录 - 爱丽丝</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; display:flex; align-items:center; justify-content:center; min-height:100vh; margin:0; background:#f6f7f9; color:#1f2937; }
  .card { background:#fff; border-radius:16px; padding:28px 32px; box-shadow:0 8px 30px rgba(0,0,0,.08); text-align:center; max-width:360px; width:90%; }
  h1 { font-size:20px; margin:0 0 8px; }
  p { font-size:14px; color:#6b7280; margin:0 0 18px; }
  img { width:220px; height:220px; border-radius:8px; border:1px solid #e5e7eb; display:none; margin:0 auto 14px; }
  .status { font-size:14px; font-weight:500; margin:10px 0; }
  .ok { color:#059669; } .err { color:#dc2626; }
  button { background:#111827; color:#fff; border:none; border-radius:8px; padding:8px 16px; font-size:13px; cursor:pointer; }
</style>
</head>
<body>
<div class="card">
  <h1>米家扫码登录</h1>
  <p>打开手机 <strong>米家 App</strong>（右上角「+」→ 扫一扫）扫描下方二维码</p>
  <img id="qr" alt="米家登录二维码" />
  <div id="status" class="status">正在获取二维码...</div>
  <button id="refresh" onclick="startLogin(true)" style="display:none">刷新二维码</button>
</div>
<script>
let timer = null;
async function startLogin(force=false) {
  clearInterval(timer);
  const st = document.getElementById('status');
  const qr = document.getElementById('qr');
  const btn = document.getElementById('refresh');
  st.className = 'status'; st.textContent = '正在获取二维码...'; btn.style.display = 'none';
  try {
    const res = await fetch('/api/mijia/login/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({force})});
    const body = await res.json();
    if (!body.success) throw new Error(body.error || '获取失败');
    const data = body.data || {};
    if (data.status === 'logged_in') {
      qr.style.display = 'none'; st.className = 'status ok'; st.textContent = '已登录米家账号！现在可以直接让爱丽丝查询和控制设备。'; btn.style.display = 'inline-block'; return;
    }
    if (data.qr_url) { qr.src = data.qr_url; qr.style.display = 'block'; }
    st.textContent = '等待米家 App 扫码确认...';
    timer = setInterval(checkStatus, 2000);
  } catch (e) {
    st.className = 'status err'; st.textContent = '失败：' + e.message; btn.style.display = 'inline-block';
  }
}
async function checkStatus() {
  try {
    const res = await fetch('/api/mijia/login/status');
    const body = await res.json();
    const data = body.data || {};
    const st = document.getElementById('status');
    const qr = document.getElementById('qr');
    const btn = document.getElementById('refresh');
    if (data.status === 'logged_in') {
      clearInterval(timer); qr.style.display = 'none'; st.className = 'status ok';
      st.textContent = '登录成功！现在可以直接问爱丽丝房间温度或控制米家设备。';
    } else if (data.status === 'error') {
      clearInterval(timer); st.className = 'status err'; st.textContent = '登录失败：' + (data.error || '超时'); btn.style.display = 'inline-block';
    }
  } catch {}
}
startLogin(false);
</script>
</body>
</html>"""
        return web.Response(text=html, content_type="text/html", charset="utf-8")

    async def handle_mijia_login_start(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        force = bool((body or {}).get("force", False))
        try:
            data = await asyncio.to_thread(get_mijia_service().start_qr_login, force)
            return web.json_response({"success": True, "data": data})
        except Exception as exc:
            logger.error(f"[APIServer] Mijia login start failed: {exc}")
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_login_status(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        try:
            data = await asyncio.to_thread(get_mijia_service().get_login_status)
            return web.json_response({"success": True, "data": data})
        except Exception as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_devices(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        refresh = request.query.get("refresh", "").lower() in ("1", "true", "yes")
        try:
            svc = get_mijia_service()
            devices = await asyncio.to_thread(svc.list_devices, refresh)
            scenes = await asyncio.to_thread(svc.list_scenes)
            return _json_utf8({"success": True, "data": {"devices": devices, "scenes": scenes}})
        except Exception as exc:
            logger.error(f"[APIServer] Mijia list devices failed: {exc}")
            return _json_utf8({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_device_status(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        try:
            data = await request.json()
            did = data.get("did")
            dev_name = data.get("dev_name") or data.get("device_name")
            prop_names = data.get("prop_names")
            result = await asyncio.to_thread(
                get_mijia_service().get_device_status,
                did=did,
                dev_name=dev_name,
                prop_names=prop_names,
            )
            return _json_utf8({"success": True, "data": result})
        except Exception as exc:
            logger.error(f"[APIServer] Mijia device status failed: {exc}")
            return _json_utf8({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_device_control(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        try:
            data = await request.json()
            did = data.get("did")
            dev_name = data.get("dev_name") or data.get("device_name")
            prop_name = data.get("prop_name")
            action_name = data.get("action_name")
            value = data.get("value")
            svc = get_mijia_service()
            if prop_name:
                result = await asyncio.to_thread(
                    svc.set_device_property,
                    prop_name=str(prop_name),
                    value=value,
                    did=did,
                    dev_name=dev_name,
                )
            elif action_name:
                result = await asyncio.to_thread(
                    svc.run_device_action,
                    action_name=str(action_name),
                    value=value if isinstance(value, list) else None,
                    did=did,
                    dev_name=dev_name,
                )
            else:
                return _json_utf8({"success": False, "error": "Missing prop_name or action_name"}, status=400)
            return _json_utf8({"success": True, "data": result})
        except Exception as exc:
            logger.error(f"[APIServer] Mijia device control failed: {exc}")
            return _json_utf8({"success": False, "error": str(exc)}, status=500)

    async def handle_mijia_scene_run(self, request: web.Request) -> web.Response:
        from core.services.mijia import get_mijia_service

        try:
            data = await request.json()
            scene = str(data.get("scene") or data.get("scene_id") or data.get("name") or "").strip()
            if not scene:
                return _json_utf8({"success": False, "error": "Missing required field: scene"}, status=400)
            result = await asyncio.to_thread(get_mijia_service().run_scene, scene)
            return _json_utf8({"success": True, "data": result})
        except Exception as exc:
            logger.error(f"[APIServer] Mijia scene run failed: {exc}")
            return _json_utf8({"success": False, "error": str(exc)}, status=500)

    async def handle_health(self, request: web.Request) -> web.Response:
        """
        GET /api/health
        Health check endpoint
        """
        xiaoai = get_xiaoai()
        audio_health = (
            xiaoai.get_audio_input_health()
            if xiaoai is not None and hasattr(xiaoai, "get_audio_input_health")
            else {}
        )
        return web.json_response({
            "success": True,
            "data": {
                "status": "healthy",
                "speaker_ready": get_speaker() is not None,
                **audio_health,
            }
        })

    async def handle_tts_doubao_v3(self, request: web.Request) -> web.Response:
        from core.services.tts.router import TTSRouter

        try:
            data = await request.json()
            text = data.get("text")
            if not text:
                return web.json_response({"success": False, "error": "Missing required field: text"}, status=400)
            speaker_id = data.get("speaker_id") or self.config.get_app_config("tts.doubao_v3.default_speaker")
            speed = float(data.get("speed", 1.0))
            blocking = bool(data.get("blocking", False))
            coro = TTSRouter._play_doubao_v3(text, tts_speaker=speaker_id, tts_speed=speed)
            if blocking:
                await coro
                return web.json_response({"success": True, "speaker_id": speaker_id, "message": f"TTS V3 played: {text}"})
            self._create_background_task(coro, name="doubao_v3_tts")
            return web.json_response({"success": True, "speaker_id": speaker_id, "message": "Playing Doubao V3 TTS in background"})
        except Exception as exc:
            logger.error(f"[APIServer] Doubao V3 TTS failed: {type(exc).__name__}: {exc}")
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_tts_doubao(self, request: web.Request) -> web.Response:
        """
        POST /api/tts/doubao
        Synthesize text using Doubao (ByteDance Volcano) TTS and play it

        Request body:
            {
                "text": "你好",                    # required
                "app_id": "your_app_id",           # optional (uses config if not provided)
                "access_key": "your_access_key",   # optional (uses config if not provided)
                "resource_id": "your_resource_id", # optional (auto-detected based on speaker_id)
                "speaker_id": "zh_female_cancan_mars_bigtts",  # optional, default voice
                "speed": 1.0,                       # optional, 0.8-2.0
                "blocking": true,                   # optional, default false
                "emotion": "happy",                 # optional, emotion for multi-emotion speakers
                "context_texts": [                   # optional, only for 2.0 speakers (only first value effective)
                    "你可以说慢一点吗？",
                    "你可以用特别痛心的语气说话吗？",
                    "你能用骄傲的语气来说话吗？"
                ]
            }
        """
        speaker_id = "<unknown>"
        resource_id_for_log = "<unknown>"
        resolved_format = "<unknown>"
        blocking = False
        use_stream = False

        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            # Get credentials from request or config
            tts_config = self.config.get_app_config("tts.doubao", {})

            app_id = data.get("app_id") or tts_config.get("app_id")
            access_key = data.get("access_key") or tts_config.get("access_key")
            # resource_id is now optional - will be auto-detected based on speaker
            resource_id = data.get("resource_id") or tts_config.get("resource_id")
            resource_id_for_log = resource_id or "<auto>"

            if not all([app_id, access_key]):
                return web.json_response(
                    {"success": False, "error": "Doubao TTS credentials not configured. Provide app_id and access_key in request or config.py"},
                    status=400
                )

            speaker_id = data.get("speaker_id") or data.get("speaker") or tts_config.get("default_speaker") or "zh_female_shuangkuaisisi_moon_bigtts"
            speed = float(data.get("speed", 1.0))
            blocking = data.get("blocking", False)
            context_texts = data.get("context_texts")  # Only supported for 2.0 speakers
            emotion = data.get("emotion")  # Emotion parameter for multi-emotion speakers

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Create TTS instance (auto-detects resource_id if not provided)
            tts = DoubaoTTS(
                app_id=app_id,
                access_key=access_key,
                resource_id=resource_id,
                speaker=speaker_id,
            )
            resolved_format = tts.resolve_audio_format(text)
            resource_id_for_log = tts.resource_id
            logger.info(
                f"[APIServer] Doubao TTS: speaker={speaker_id}, resource_id={tts.resource_id}, format={resolved_format}"
            )

            use_stream = tts_config.get("stream", False)
            if use_stream:
                async def play_tts_stream():
                    play_fn = (
                        open_xiaoai_server.tts_stream_play
                        if blocking
                        else open_xiaoai_server.tts_stream_play_background
                    )
                    await play_fn(
                        text,
                        app_id=app_id,
                        access_key=access_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )

                if blocking:
                    await play_tts_stream()
                else:
                    await play_tts_stream()
            else:
                async def play_tts_audio():
                    play_fn = (
                        open_xiaoai_server.tts_play
                        if blocking
                        else open_xiaoai_server.tts_play_background
                    )
                    await play_fn(
                        text,
                        app_id=app_id,
                        access_key=access_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )
                    logger.debug("[APIServer] Finished playing TTS audio")

                if blocking:
                    try:
                        await play_tts_audio()
                    except Exception as e:
                        return web.json_response(
                            {"success": False, "error": f"TTS playback failed: {str(e)}"},
                            status=500
                        )
                else:
                    await play_tts_audio()

            if blocking:
                return web.json_response({
                    "success": True,
                    "message": f"TTS played: {text[:50]}..." if len(text) > 50 else f"TTS played: {text}",
                    "speaker_id": speaker_id,
                })

            return web.json_response(
                {
                    "success": True,
                    "message": "TTS request accepted for background playback",
                    "speaker_id": speaker_id,
                    "accepted": True,
                    "blocking": False,
                },
                status=202,
            )

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(
                f"[APIServer] Doubao TTS failed: "
                f"speaker={speaker_id}, resource_id={resource_id_for_log}, "
                f"format={resolved_format}, blocking={blocking}, stream={use_stream}, "
                f"error={type(e).__name__}: {e}"
            )
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_tts_voices(self, request: web.Request) -> web.Response:
        """
        GET /api/tts/doubao_voices
        Get available TTS voices for Doubao

        Query params:
            - version: "1.0", "2.0", or "all" (optional, default shows all)
        """
        try:
            tts_config = self.config.get_app_config("tts.doubao", {})
            resource_id = tts_config.get("resource_id", "")

            # Get version from query param or auto-detect from resource_id
            version = request.query.get("version", "all")

            if version == "2.0":
                voices = DoubaoTTS.VOICES_2_0
            elif version == "1.0":
                voices = DoubaoTTS.VOICES_1_0
            else:
                voices = DoubaoTTS.list_voices()
                # Add version info for all voices
                return web.json_response({
                    "success": True,
                    "data": {
                        "provider": "doubao",
                        "resource_id": resource_id,
                        "versions": {
                            "1.0": {
                                "count": len(DoubaoTTS.VOICES_1_0),
                                "description": "豆包语音合成模型1.0",
                                "voices": DoubaoTTS.VOICES_1_0
                            },
                            "2.0": {
                                "count": len(DoubaoTTS.VOICES_2_0),
                                "description": "豆包语音合成模型2.0 - 支持情感变化、指令遵循、ASMR",
                                "voices": DoubaoTTS.VOICES_2_0
                            }
                        },
                        "total_voices": len(voices)
                    }
                })

            return web.json_response({
                "success": True,
                "data": {
                    "provider": "doubao",
                    "version": version,
                    "resource_id": resource_id,
                    "voices": voices,
                    "count": len(voices)
                }
            })
        except Exception as e:
            logger.error(f"[APIServer] Error getting voices: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_history_api(self, request: web.Request) -> web.Response:
        """GET /api/history?date=YYYY-MM-DD"""
        dates = list_dates()
        date_str = request.query.get("date", "").strip()
        if not date_str and dates:
            date_str = dates[0]
        items = read_date(date_str) if date_str else []
        return web.json_response(
            {
                "success": True,
                "data": {
                    "dates": dates,
                    "date": date_str,
                    "count": len(items),
                    "items": items,
                },
            }
        )

