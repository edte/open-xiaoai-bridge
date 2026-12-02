"""Mi Home (Mijia) cloud service wrapper using mijiaAPI."""

import threading
import time
from pathlib import Path
from typing import Any

from core.utils.logger import logger

AUTH_PATH = Path("/app/mijia/auth.json")
_DEVICE_CACHE_TTL = 60.0


class MijiaService:
    """Thread-safe wrapper around mijiaAPI for QR login, device queries, and control."""

    def __init__(self, auth_path: Path = AUTH_PATH):
        self.auth_path = auth_path
        self._lock = threading.Lock()
        self._api = None
        self._login_status: dict[str, Any] = {"status": "idle"}
        self._login_thread: threading.Thread | None = None
        self._devices_cache: list[dict[str, Any]] | None = None
        self._devices_cache_ts: float = 0.0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.auth_path.is_file():
            return
        try:
            from mijiaAPI import mijiaAPI

            api = mijiaAPI(auth_data_path=str(self.auth_path))
            if api.available:
                self._api = api
                self._login_status = {"status": "logged_in"}
                logger.info(f"[Mijia] Loaded saved auth from {self.auth_path}")
        except Exception as exc:
            logger.warning(f"[Mijia] Failed to load saved auth: {exc}")

    def _ensure_api(self):
        with self._lock:
            api = self._api
            if api is None and self.auth_path.is_file():
                from mijiaAPI import mijiaAPI

                api = mijiaAPI(auth_data_path=str(self.auth_path))
                self._api = api
        if api is None:
            raise RuntimeError("米家尚未登录，请先在浏览器打开 http://192.168.31.1:9092/api/mijia/login 扫码登录")
        if not api.available:
            try:
                api._refresh_token()
            except Exception as exc:
                raise RuntimeError(f"米家登录已过期，请重新扫码登录: {exc}") from exc
        return api

    def get_login_status(self) -> dict[str, Any]:
        with self._lock:
            status = dict(self._login_status)
            has_api = self._api is not None
        if status.get("status") != "waiting" and has_api:
            try:
                if self._api.available:
                    return {"status": "logged_in", "auth_file": str(self.auth_path)}
            except Exception:
                pass
        return status

    def start_qr_login(self, force: bool = False) -> dict[str, Any]:
        from mijiaAPI import mijiaAPI

        with self._lock:
            if (
                not force
                and self._login_status.get("status") == "waiting"
                and self._login_thread
                and self._login_thread.is_alive()
            ):
                return dict(self._login_status)

        self.auth_path.parent.mkdir(parents=True, exist_ok=True)
        login_api = mijiaAPI(auth_data_path=str(self.auth_path))
        if force:
            login_api.auth_data = {}

        login_data = login_api._get_qr_login_data()
        if login_data.get("refreshed"):
            with self._lock:
                self._api = login_api
                self._login_status = {"status": "logged_in", "auth_file": str(self.auth_path)}
                self._devices_cache = None
            return dict(self._login_status)

        info = {
            "status": "waiting",
            "qr_url": login_data.get("qr", ""),
            "login_url": login_data.get("loginUrl", ""),
            "started_at": int(time.time()),
        }

        def _poll():
            try:
                login_api._complete_qr_login(login_data)
                with self._lock:
                    self._api = login_api
                    self._login_status = {"status": "logged_in", "auth_file": str(self.auth_path)}
                    self._devices_cache = None
                logger.info("[Mijia] QR login succeeded")
            except Exception as exc:
                logger.warning(f"[Mijia] QR login failed: {exc}")
                with self._lock:
                    self._login_status = {"status": "error", "error": str(exc)}

        thread = threading.Thread(target=_poll, name="mijia-qr-login", daemon=True)
        with self._lock:
            self._login_status = info
            self._login_thread = thread
        thread.start()
        return dict(info)

    def list_devices(self, refresh: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if (
                not refresh
                and self._devices_cache is not None
                and (now - self._devices_cache_ts) < _DEVICE_CACHE_TTL
            ):
                return list(self._devices_cache)

        api = self._ensure_api()
        raw_devices = api.get_devices_list() + api.get_shared_devices_list()
        homes = api.get_homes_list()

        did_location: dict[str, tuple[str, str]] = {}
        for home in homes:
            home_name = home.get("name", "")
            for room in home.get("roomlist", []) or []:
                room_name = room.get("name", "")
                for did in room.get("dids", []) or []:
                    did_location[str(did)] = (home_name, room_name)

        devices: list[dict[str, Any]] = []
        seen: set[str] = set()
        for dev in raw_devices:
            did = str(dev.get("did", ""))
            if not did or did in seen:
                continue
            seen.add(did)
            home_name, room_name = did_location.get(did, ("", ""))
            devices.append({
                "did": did,
                "name": dev.get("name", ""),
                "home": home_name,
                "room": room_name,
                "model": dev.get("model", ""),
                "is_online": bool(dev.get("isOnline", False)),
                "spec_type": dev.get("spec_type", ""),
            })

        with self._lock:
            self._devices_cache = devices
            self._devices_cache_ts = now
        return list(devices)

    def list_scenes(self) -> list[dict[str, Any]]:
        api = self._ensure_api()
        scenes = api.get_scenes_list()
        return [
            {
                "scene_id": str(s.get("scene_id", "")),
                "name": s.get("name", ""),
                "home_id": str(s.get("home_id", "")),
            }
            for s in scenes
        ]

    def _resolve_device(self, did: str | None = None, dev_name: str | None = None) -> dict[str, Any]:
        devices = self.list_devices()
        did = (did or "").strip()
        dev_name = (dev_name or "").strip()

        if did:
            for d in devices:
                if d["did"] == did:
                    return d
            raise ValueError(f"未找到 did={did} 的米家设备")

        if not dev_name:
            raise ValueError("必须提供 did 或 dev_name")

        # 1. Exact name match
        exact = [d for d in devices if d["name"] == dev_name]
        if len(exact) == 1:
            return exact[0]

        # 2. Match room + name or substring
        needle = dev_name.lower()
        partial = [
            d for d in devices
            if needle in d["name"].lower()
            or needle in f"{d['room']}{d['name']}".lower()
        ]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            candidates = ", ".join(f"{d['room']}{d['name']}(did={d['did']})" for d in partial[:6])
            raise ValueError(f"匹配到多个设备，请指定 did 或更精确的名称: {candidates}")

        raise ValueError(f"未找到名称包含 '{dev_name}' 的米家设备")

    def get_device_status(
        self,
        *,
        did: str | None = None,
        dev_name: str | None = None,
        prop_names: list[str] | None = None,
    ) -> dict[str, Any]:
        from mijiaAPI import get_device_info

        api = self._ensure_api()
        dev = self._resolve_device(did=did, dev_name=dev_name)
        spec_type = dev.get("spec_type")
        if not spec_type:
            raise ValueError(f"设备 {dev['name']} 缺少 spec_type，无法读取属性")

        dev_info = get_device_info(spec_type, cache_path=api.auth_data_path.parent)
        raw_props = dev_info.get("properties", []) or []
        wanted = set(prop_names) if prop_names else None

        read_targets: list[tuple[dict[str, Any], dict[str, Any]]] = []
        writable_props: list[dict[str, Any]] = []
        for prop in raw_props:
            name = prop.get("name", "")
            rw = prop.get("rw", "")
            if "w" in rw:
                entry: dict[str, Any] = {
                    "name": name,
                    "desc": prop.get("description", ""),
                    "type": prop.get("type", ""),
                }
                if prop.get("range"):
                    entry["range"] = prop["range"]
                if prop.get("value-list"):
                    entry["values"] = prop["value-list"]
                writable_props.append(entry)
            if "r" in rw and (wanted is None or name in wanted or name.replace("-", "_") in wanted):
                method = dict(prop["method"])
                method["did"] = dev["did"]
                read_targets.append((prop, method))

        properties: dict[str, Any] = {}
        if read_targets:
            batch_results = api.get_devices_prop([m for _, m in read_targets])
            if isinstance(batch_results, dict):
                batch_results = [batch_results]
            for (prop, _), res in zip(read_targets, batch_results):
                name = prop.get("name", "")
                if res.get("code") == 0:
                    properties[name] = {
                        "value": res.get("value"),
                        "desc": prop.get("description", ""),
                    }
                    if prop.get("unit"):
                        properties[name]["unit"] = prop["unit"]
                else:
                    properties[name] = {
                        "error_code": res.get("code"),
                        "desc": prop.get("description", ""),
                    }

        actions = [
            {"name": a.get("name", ""), "desc": a.get("description", "")}
            for a in (dev_info.get("actions", []) or [])
        ]

        return {
            "device": dev,
            "properties": properties,
            "writable_properties": writable_props,
            "actions": actions,
        }

    def set_device_property(
        self,
        *,
        prop_name: str,
        value: Any,
        did: str | None = None,
        dev_name: str | None = None,
    ) -> dict[str, Any]:
        from mijiaAPI import mijiaDevice

        api = self._ensure_api()
        dev = self._resolve_device(did=did, dev_name=dev_name)
        device = mijiaDevice(api, did=dev["did"], sleep_time=0)
        device.set(prop_name, value)
        return {
            "did": dev["did"],
            "name": dev["name"],
            "prop_name": prop_name,
            "value": value,
        }

    def run_device_action(
        self,
        *,
        action_name: str,
        value: list[Any] | None = None,
        did: str | None = None,
        dev_name: str | None = None,
    ) -> dict[str, Any]:
        from mijiaAPI import mijiaDevice

        api = self._ensure_api()
        dev = self._resolve_device(did=did, dev_name=dev_name)
        device = mijiaDevice(api, did=dev["did"], sleep_time=0)
        device.run_action(action_name, value=value)
        return {
            "did": dev["did"],
            "name": dev["name"],
            "action_name": action_name,
        }

    def run_scene(self, scene_id_or_name: str) -> dict[str, Any]:
        api = self._ensure_api()
        target = str(scene_id_or_name or "").strip()
        if not target:
            raise ValueError("必须提供 scene 名称或 ID")
        scenes = api.get_scenes_list()
        for s in scenes:
            if str(s.get("scene_id", "")) == target or s.get("name", "") == target:
                api.run_scene(scene_id=s["scene_id"], home_id=s["home_id"])
                return {"scene_id": str(s["scene_id"]), "name": s.get("name", "")}
        raise ValueError(f"未找到米家场景: {target}")


_mijia_service: MijiaService | None = None


def get_mijia_service() -> MijiaService:
    global _mijia_service
    if _mijia_service is None:
        _mijia_service = MijiaService()
    return _mijia_service
