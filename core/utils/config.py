import json
import re
import socket
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from core.utils.config_loader import (
    ensure_config_module_loaded,
    get_config_path,
    get_runtime_settings_path,
    load_config_module,
)
from core.utils.file import read_file, write_file
from core.utils.logger import logger

# Only non-secret runtime tuning keys may be overridden via runtime_settings.json.
# Credentials and executable Python hooks live exclusively in root-owned config.py.
RUNTIME_SETTINGS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "wakeup.keywords",
        "wakeup.timeout",
        "kws",
        "vad",
        "audio_input",
        "xiaoai",
        "openai.tts_provider",
        "openai.tts_speaker",
        "openai.tts_speed",
        "openai.session_tts_speakers",
        "openai.exit_keywords",
        "openai.session_idle_timeout",
        "openai.response_timeout",
        "openai.streaming_tts",
        "tts.doubao_v3.default_speaker",
        "tts.doubao_v3.speed",
        "tts.doubao_v3.instructions",
        "asr.doubao.poll_interval",
        "asr.doubao.language",
        "asr.doubao.max_wait_seconds",
    }
)

RUNTIME_SETTINGS_BLOCKED_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "access_key",
        "app_key",
        "app_id",
        "token",
        "auth_token",
        "secret",
        "password",
        "before_wakeup",
        "after_wakeup",
        "base_url",
    }
)


def _clone_config_value(value: Any) -> Any:
    """Clone dicts/lists without trying to deepcopy Python callables/hooks."""
    if isinstance(value, dict):
        return {k: _clone_config_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_config_value(v) for v in value]
    return value


def _strip_blocked_keys(value: Any, prefix: str) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).strip().lower()
            full_path = f"{prefix}.{k}" if prefix else str(k)
            if key_lower in RUNTIME_SETTINGS_BLOCKED_KEYS:
                logger.warning(
                    f"[Config] Rejected protected key in runtime_settings.json: {full_path}"
                )
                continue
            cleaned[k] = _strip_blocked_keys(v, full_path)
        return cleaned
    if isinstance(value, list):
        return [_strip_blocked_keys(item, prefix) for item in value]
    return value


def _deep_merge_safe(base: dict[str, Any], patch: dict[str, Any], prefix: str) -> dict[str, Any]:
    merged = _clone_config_value(base)
    for k, v in patch.items():
        key_lower = str(k).strip().lower()
        full_path = f"{prefix}.{k}" if prefix else str(k)
        if key_lower in RUNTIME_SETTINGS_BLOCKED_KEYS:
            logger.warning(
                f"[Config] Rejected protected key in runtime_settings.json: {full_path}"
            )
            continue
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_safe(merged[k], v, full_path)
        else:
            merged[k] = _strip_blocked_keys(v, full_path)
    return merged


def apply_runtime_settings_overlay(
    base_config: dict[str, Any], overlay: dict[str, Any]
) -> dict[str, Any]:
    """Merge allowlisted non-secret runtime settings onto a cloned base APP_CONFIG."""
    merged = _clone_config_value(base_config)
    if not isinstance(overlay, dict) or not overlay:
        return merged

    def _apply_node(target: dict[str, Any], patch: dict[str, Any], prefix: str) -> None:
        for key, value in patch.items():
            key_str = str(key)
            full_path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.strip().lower() in RUNTIME_SETTINGS_BLOCKED_KEYS:
                logger.warning(
                    f"[Config] Rejected protected key in runtime_settings.json: {full_path}"
                )
                continue

            if full_path in RUNTIME_SETTINGS_ALLOWLIST:
                if isinstance(value, dict) and isinstance(target.get(key_str), dict):
                    target[key_str] = _deep_merge_safe(target[key_str], value, full_path)
                else:
                    target[key_str] = _strip_blocked_keys(value, full_path)
                continue

            child_prefix = f"{full_path}."
            if isinstance(value, dict) and any(
                allowed.startswith(child_prefix) for allowed in RUNTIME_SETTINGS_ALLOWLIST
            ):
                if not isinstance(target.get(key_str), dict):
                    target[key_str] = {}
                _apply_node(target[key_str], value, full_path)
                continue

            logger.warning(
                f"[Config] Ignored non-allowlisted key in runtime_settings.json: {full_path}"
            )

    _apply_node(merged, overlay, "")
    return merged


def load_runtime_settings_file(path: Path) -> dict[str, Any]:
    """Load optional JSON runtime_settings.json safely."""
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            logger.warning(
                f"[Config] runtime_settings.json must be a JSON object ({path}); ignoring"
            )
            return {}
        return data
    except Exception as exc:
        logger.warning(f"[Config] Failed to read runtime_settings.json ({path}): {exc}")
        return {}


class ConfigManager:
    """配置管理器 - 单例模式"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """确保单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化配置管理器"""
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self._state_lock = threading.RLock()
        self._reload_listeners: list[Callable[[dict[str, Any], dict[str, Any]], None]] = []
        self._config_path = get_config_path()
        self._runtime_settings_path = get_runtime_settings_path()
        self._config_module_name = "config"

        ensure_config_module_loaded()
        self._app_config = self._load_app_config()

        self._config = {
            "CLIENT_ID": None,
            "DEVICE_ID": self.get_app_config("xiaozhi.DEVICE_ID"),
            "NETWORK": self.get_app_config("xiaozhi", {}),
            "MQTT_INFO": None,
        }

        self._initialize_client_id()
        self._initialize_device_id()
        self._initialize_mqtt_info()

    def _load_app_config(self) -> dict[str, Any]:
        """加载 config.py 中的 APP_CONFIG，并叠加安全白名单 runtime_settings.json。"""
        module = ensure_config_module_loaded()
        app_config = getattr(module, "APP_CONFIG", None)
        if not isinstance(app_config, dict):
            raise ValueError("config.APP_CONFIG must be a dict")
        overlay = load_runtime_settings_file(self._runtime_settings_path)
        return apply_runtime_settings_overlay(app_config, overlay)

    def get_config_path(self) -> Path:
        """返回配置文件路径。"""
        return self._config_path

    def get_runtime_settings_path(self) -> Path:
        """返回非敏感运行时 JSON 覆盖文件路径。"""
        return self._runtime_settings_path

    def get_app_config(self, path: str | None = None, default: Any = None) -> Any:
        """获取运行时 APP_CONFIG。"""
        with self._state_lock:
            if not path:
                return self._app_config

            value: Any = self._app_config
            for key in path.split("."):
                if not isinstance(value, dict):
                    return default
                value = value.get(key, default)
                if value is default:
                    return default
            return value

    def add_reload_listener(
        self, callback: Callable[[dict[str, Any], dict[str, Any]], None]
    ) -> None:
        """注册配置重载监听器。"""
        with self._state_lock:
            if callback not in self._reload_listeners:
                self._reload_listeners.append(callback)

    def reload_app_config(self) -> bool:
        """重新加载 config.py 与 runtime_settings.json，并同步运行时配置。"""
        with self._state_lock:
            module = load_config_module(force_reload=True)
            base_config = getattr(module, "APP_CONFIG", None)
            if not isinstance(base_config, dict):
                raise ValueError("config.APP_CONFIG must be a dict")
            overlay = load_runtime_settings_file(self._runtime_settings_path)
            next_config = apply_runtime_settings_overlay(base_config, overlay)

            previous_config = self._app_config
            self._app_config = next_config

            self._config["DEVICE_ID"] = self.get_app_config("xiaozhi.DEVICE_ID")
            self._config["NETWORK"] = self.get_app_config("xiaozhi", {})
            self._initialize_device_id()

            listeners = list(self._reload_listeners)

        for listener in listeners:
            try:
                listener(previous_config, next_config)
            except Exception:
                continue

        return True

    def get_client_id(self) -> str:
        """获取客户端ID"""
        with self._state_lock:
            return self._config["CLIENT_ID"]

    def get_device_id(self) -> Optional[str]:
        """获取设备ID"""
        with self._state_lock:
            return self._config.get("DEVICE_ID")

    def get_network_config(self) -> dict:
        """获取网络配置"""
        with self._state_lock:
            return self._config["NETWORK"]

    def get_config(self, path: str, default: Any = None) -> Any:
        """
        通过路径获取配置值
        """
        with self._state_lock:
            try:
                value = self._config
                for key in path.split("."):
                    value = value[key]
                return value
            except (KeyError, TypeError):
                return default

    def update_config(self, path: str, value: Any) -> bool:
        """
        更新特定配置项
        """
        with self._state_lock:
            try:
                current = self._config
                *parts, last = path.split(".")
                for part in parts:
                    current = current.setdefault(part, {})
                current[last] = value
                return True
            except Exception:
                return False

    def update_config_file(self, path: str, value: Any):
        """
        更新 config.py 文件中的特定配置项
        """
        write_file(
            "config.py",
            re.sub(
                r'"{}"\s*:\s*"[^"]*"'.format(path),
                f'"{path}": "{value}"',
                read_file("config.py"),
            ),
        )

    @classmethod
    def instance(cls):
        """获取配置管理器实例（线程安全）"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def get_mac_address(self):
        mac = uuid.UUID(int=uuid.getnode()).hex[-12:]
        return ":".join([mac[i : i + 2] for i in range(0, 12, 2)])

    def generate_uuid(self) -> str:
        return str(uuid.uuid4())

    def get_local_ip(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    def _initialize_client_id(self):
        """确保存在客户端ID"""
        if not self._config["CLIENT_ID"]:
            client_id = self.generate_uuid()
            self.update_config("CLIENT_ID", client_id)

    def _initialize_device_id(self):
        """确保存在设备ID"""
        if self._config["DEVICE_ID"]:
            # 检查设备 ID 是否符合 MAC 地址格式(如 a6:85:b4:9c:09:66)
            mac_pattern = re.compile(r"^([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})$")
            if not mac_pattern.match(self._config["DEVICE_ID"]):
                self._config["DEVICE_ID"] = None

        if not self._config["DEVICE_ID"]:
            try:
                device_hash = self.get_mac_address()
                self.update_config("DEVICE_ID", device_hash)
                self.update_config_file("DEVICE_ID", device_hash)
            except Exception:
                pass

    def refresh_mqtt_info(self):
        """刷新 MQTT 信息"""
        if not self._config["MQTT_INFO"]:
            self._initialize_mqtt_info()

    def _initialize_mqtt_info(self):
        try:
            mqtt_info = self._get_ota_version()
            if mqtt_info:
                self.update_config("MQTT_INFO", mqtt_info)
                return mqtt_info
            else:
                return self.get_config("MQTT_INFO")
        except Exception:
            return self.get_config("MQTT_INFO")

    def _get_ota_version(self):
        """获取OTA服务器的MQTT信息"""
        MAC_ADDR = self.get_device_id()
        OTA_URL = self.get_config("NETWORK.OTA_URL")
        headers = {
            "Activation-Version": "1",
            "Device-Id": MAC_ADDR,
            "Content-Type": "application/json",
            "Accept-Language": "zh-CN",
        }

        # 构建设备信息 payload
        payload = {
            "mac_address": MAC_ADDR,
            "board": {
                "type": "lc-esp32-s3",
                "name": "立创ESP32-S3开发板",
                "features": ["wifi", "ble", "psram", "octal_flash"],
                "ip": self.get_local_ip(),
                "mac": MAC_ADDR,
            },
            "application": {
                "name": "xiaozhi",
                "version": "1.6.0",
                "compile_time": "2025-4-16T12:00:00Z",
                "idf_version": "v5.3.2",
            },
            "psram_size": 8388608,  # 8MB PSRAM
            "minimum_free_heap_size": 7265024,  # 最小可用堆内存
            "chip_model_name": "esp32s3",  # 芯片型号
            "chip_info": {
                "model": 9,  # ESP32-S3
                "cores": 2,
                "revision": 0,  # 芯片版本修订
                "features": 20,  # WiFi + BLE + PSRAM
            },
            "partition_table": [],
            "ota": {"label": "factory"},
        }

        try:
            # 发送请求到OTA服务器
            response = requests.post(
                OTA_URL,
                headers=headers,
                json=payload,
                timeout=10,
            )

            # 检查HTTP状态码
            if response.status_code != 200:
                raise ValueError(f"OTA服务器返回错误状态码: {response.status_code}")

            # 解析JSON数据
            response_data = response.json()

            if "mqtt" in response_data:
                return response_data["mqtt"]
            else:
                raise ValueError("OTA服务器返回的数据无效，请检查服务器状态或MAC地址！")
        except requests.Timeout:
            raise ValueError("OTA请求超时！请稍后重试。")
        except requests.RequestException:
            raise ValueError("无法连接到OTA服务器，请检查网络连接！")
