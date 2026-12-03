import asyncio
import hashlib
from pathlib import Path


ALICE_NAMES = ("爱丽丝", "艾丽丝", "爱莉丝", "艾莉丝", "爱丽思")


async def _play_alice_prompt(speaker, text: str):
    """Play a short prompt with Doubao V3 voice, cached by speaker+speed+text."""
    from core.services.tts.doubao_v3 import DoubaoV3TTS

    v3_cfg = APP_CONFIG.get("tts", {}).get("doubao_v3", {})
    openai_cfg = APP_CONFIG.get("openai", {})
    voice = openai_cfg.get("tts_speaker") or v3_cfg.get("default_speaker", "")
    speed = float(openai_cfg.get("tts_speed", 1.0))

    if openai_cfg.get("tts_provider") == "doubao_v3" and v3_cfg.get("api_key") and voice:
        cache_dir = Path("/app/core/assets/sounds/cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(f"{voice}|{speed}|{text}".encode("utf-8")).hexdigest()[:12]
        cache_file = cache_dir / f"alice_{digest}.mp3"
        try:
            if not cache_file.is_file():
                tts = DoubaoV3TTS.from_config(v3_cfg, speaker_override=voice, speed_override=speed)
                cache_file.write_bytes(await tts.synthesize(text))
            await speaker.play(server_file=str(cache_file), blocking=True)
            return
        except Exception:
            pass

    await speaker.play(text=text)


async def before_wakeup(speaker, text, source, app):
    """Handle wake-word or XiaoAI ASR events and route to DeepSeek (openai)."""
    if source == "kws":
        if "".join(text.split()) in APP_CONFIG["wakeup"]["keywords"]:
            return "openai"
        return None

    if source == "xiaoai":
        if any(text in (name, f"召唤{name}", f"叫{name}") for name in ALICE_NAMES):
            await speaker.abort_xiaoai()
            return "openai"

        for prefix in ("让爱丽丝", "问爱丽丝"):
            if prefix in text:
                await speaker.abort_xiaoai()
                question = text.replace(prefix, "", 1).strip()
                if question:
                    await app.send_to_openai_and_play_reply(question)
                return None

    return None


async def after_wakeup(speaker, source=None, session_key=None):
    """Play a brief farewell when exiting continuous conversation."""
    if source == "openai":
        await _play_alice_prompt(speaker, '拜拜啦，有事再叫我哦！')


APP_CONFIG = {
    "wakeup": {
        "keywords": [
            *ALICE_NAMES,
            "你好爱丽丝",
        ],
        "timeout": 20,
        "before_wakeup": before_wakeup,
        "after_wakeup": after_wakeup,
    },
    "kws": {
        "keywords_score": 2.5,
        "keywords_threshold": 0.15,
        "min_silence_duration": 480,
    },
    "vad": {
        "threshold": 0.06,
        "min_speech_duration": 250,
        "min_silence_duration": 500,
    },
    "audio_input": {
        "gain": 1.8,
    },
    "asr": {
        "model": "doubao",
        "int8": True,
        "doubao": {
            "mode": "standard",
            "app_key": "",
            "access_key": "",
            "resource_id": "volc.seedasr.auc",
            "language": "",
            "submit_timeout": 10,
            "query_timeout": 10,
            "poll_interval": 0.2,
            "max_wait_seconds": 20,
        },
    },
    "xiaozhi": {
        "OTA_URL": "http://127.0.0.1:8003/xiaozhi/ota/",
        "WEBSOCKET_URL": "ws://127.0.0.1:8000/xiaozhi/v1/",
        "WEBSOCKET_ACCESS_TOKEN": "",
        "DEVICE_ID": "",
        "VERIFICATION_CODE": "",
    },
    "xiaoai": {
        "continuous_conversation_mode": False,
        "exit_command_keywords": ["停止", "退下", "退出", "下去吧"],
        "max_listening_retries": 2,
        "exit_prompt": "再见",
        "continuous_conversation_keywords": [],
    },
    "tts": {
        "doubao": {
            "app_id": "",
            "access_key": "",
            "default_speaker": "saturn_zh_female_tiaopigongzhu_tob",
            "audio_format": "pcm",
            "stream": True,
        },
        "doubao_v3": {
            "api_key": "",
            "model_id": "doubao-seed-tts-3.0",
            "default_speaker": "ICL_uranus_female_zh_bingjiaojiejie_tob_v3",
            "language_code": "zh",
            "format": "mp3",
            "sample_rate": 24000,
            "bit_rate": 64000,
            "instructions": [],
        },
    },
    "openclaw": {
        "url": "ws://127.0.0.1:18789",
        "token": "",
        "input_mode": "xiaoai_asr",
        "session_key": "agent:main:open-xiaoai-bridge",
        "identity_path": "/app/openclaw/identity/device.json",
        "tts_speed": 1.0,
        "tts_speaker": "xiaoai",
        "agent_tts_speakers": {},
        "response_timeout": 120,
        "exit_keywords": ["退出", "停止", "再见", "拜拜", "退下"],
        "rule_prompt": "注意：请直接用口语化纯文字回答，不要使用 markdown、代码块或列表符号，字数控制在300字以内。",
        "rule_prompt_for_skill": "",
    },
    "openai": {
        "transport": "picoclaw",
        "base_url": "ws://127.0.0.1:18790/pico/ws",
        "api_key": "",
        "model": "deepseek-flash",
        "input_mode": "local_asr",
        "wakeup_sound": "/app/core/assets/sounds/cache/alice_c224c1828c28.mp3",
        "session_key": "agent:alice:open-xiaoai-bridge",
        "session_header": "",
        "system_prompt": "你是爱丽丝，一个聪明、温柔、自然口语化的语音助手。你的回答会直接通过智能音箱朗读给用户听，请始终使用中文回复，简明扼要、像朋友聊天一样自然，不要使用 markdown、星号、编号列表或表情符号。",
        "temperature": 1.2,
        "max_tokens": 1536,
        "history_max_messages": 20,
        "session_idle_timeout": 1200,
        "response_timeout": 120,
        "tts_provider": "doubao_v3",
        "tts_speed": 1.0,
        "tts_speaker": "ICL_uranus_female_zh_bingjiaojiejie_tob_v3",
        "session_tts_speakers": {},
        "exit_keywords": ["退出", "停止", "再见", "拜拜", "退下", "Bye bye", "Bye byイ", "Byイ bye"],
        "rule_prompt": "注意：请用适合朗读的纯文字直接回答，不要使用 Markdown、星号、代码块或列表符号。日常问题用一句话，尽量控制在30字以内。用户明确要求详细说明时再展开。只听到唤醒词时回“我在”。句子无法理解时只说“没听清，请再说一次”。",
        "rule_prompt_url": "http://192.168.31.1:18800/api/workspace/settings/voice",
        "rule_prompt_for_skill": "",
        "extra_body": {},
    },
    "qwenpaw": {
        "base_url": "http://127.0.0.1:8088",
        "agent_id": "default",
        "user_id": "open-xiaoai-bridge",
        "input_mode": "xiaoai_asr",
        "session_key": "agent:default:open-xiaoai-bridge",
        "send_path": "/api/console/chat/task",
        "task_status_path": "/api/console/chat/task/{task_id}",
        "auth_token": "",
        "response_timeout": 120,
        "poll_interval": 0.5,
        "tts_speed": 1.0,
        "tts_speaker": "xiaoai",
        "session_tts_speakers": {},
        "exit_keywords": ["退出", "停止", "再见", "拜拜", "退下"],
        "rule_prompt": "",
        "rule_prompt_for_skill": "",
    },
}
