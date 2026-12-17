"""Application configuration.

Settings are layered (highest priority first):
    1. Values passed explicitly to ``Settings(...)``
    2. Environment variables, prefixed ``PPE_`` with ``__`` as nested delimiter
       e.g. ``PPE_MODEL__CONFIDENCE=0.4`` or ``PPE_NOTIFY__SMTP_PASSWORD=...``
    3. A ``.env`` file in the working directory
    4. The YAML file at ``$PPE_CONFIG`` (default ``config/settings.yaml``)
    5. Defaults defined below

Secrets (passwords, tokens, webhook URLs) are never written back to YAML by
``save_settings`` - they belong in the environment / secret manager.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from ppe_guard.classes import PPE_ITEMS

DEFAULT_CONFIG_PATH = Path(os.environ.get("PPE_CONFIG", "config/settings.yaml"))

SECRET_FIELDS = {
    "smtp_password",
    "slack_webhook_url",
    "webhook_url",
    "telegram_bot_token",
}


class ModelSettings(BaseModel):
    weights: str = Field("models/ppe_best.pt", description="Path to PPE detection weights (.pt/.onnx/OpenVINO dir)")
    fallback_weights: str = Field("yolo11n.pt", description="Used when `weights` is missing (person-only demo mode)")
    confidence: float = Field(0.35, ge=0.01, le=0.99)
    iou: float = Field(0.5, ge=0.05, le=0.95)
    imgsz: int = Field(640, ge=160, le=1920)
    device: str = Field("auto", description="auto | cpu | cuda | cuda:0 | mps")
    half: bool = Field(False, description="FP16 inference (CUDA only)")


class ComplianceSettings(BaseModel):
    required_ppe: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    min_overlap: float = Field(
        0.3, ge=0.0, le=1.0, description="Fraction of a PPE box that must fall in a person's body region"
    )
    missing_is_violation: bool = Field(
        True, description="Treat a required item that is neither seen nor explicitly missing as a violation"
    )
    min_person_height_px: int = Field(
        100, ge=0, description="Persons smaller than this are too far away to judge and are skipped"
    )

    @field_validator("required_ppe")
    @classmethod
    def _valid_items(cls, v: list[str]) -> list[str]:
        unknown = [i for i in v if i not in PPE_ITEMS]
        if unknown:
            raise ValueError(f"Unknown PPE items {unknown}; valid: {sorted(PPE_ITEMS)}")
        return list(dict.fromkeys(v))


class AlertSettings(BaseModel):
    enabled: bool = True
    persistence_seconds: float = Field(
        1.5, ge=0, description="Violation must persist this long on a tracked worker before alerting"
    )
    gap_tolerance_seconds: float = Field(1.0, ge=0, description="Detection gaps shorter than this don't reset persistence")
    cooldown_seconds: float = Field(60, ge=0, description="Minimum time between repeated alerts for the same worker+violation")
    max_alerts_per_minute: int = Field(30, ge=1, description="Global rate limit for outbound notifications")
    save_snapshots: bool = True
    sound: bool = True


class NotifySettings(BaseModel):
    email_enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_use_tls: bool = True
    smtp_user: str = ""
    smtp_password: SecretStr = SecretStr("")
    email_from: str = ""
    email_to: list[str] = Field(default_factory=list)

    slack_enabled: bool = False
    slack_webhook_url: SecretStr = SecretStr("")

    webhook_enabled: bool = False
    webhook_url: SecretStr = SecretStr("")

    telegram_enabled: bool = False
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""

    timeout_seconds: float = 10.0
    max_retries: int = 3


class CameraConfig(BaseModel):
    name: str
    source: str = Field(..., description="Webcam index ('0'), video file path, or rtsp/http URL")
    zone: str = "General"
    enabled: bool = True
    required_ppe: list[str] | None = Field(None, description="Overrides compliance.required_ppe for this camera")

    @field_validator("source", mode="before")
    @classmethod
    def _coerce_source(cls, v: Any) -> str:
        return str(v)


class StreamSettings(BaseModel):
    cameras: list[CameraConfig] = Field(
        default_factory=lambda: [CameraConfig(name="Webcam", source="0", zone="Demo", enabled=False)]
    )
    process_every_n_frames: int = Field(1, ge=1, description="Skip frames to save compute on slow hardware")
    max_display_fps: float = Field(15, gt=0)
    reconnect_delay_seconds: float = Field(3, ge=0.5)
    stats_flush_seconds: float = Field(10, ge=1)


class StorageSettings(BaseModel):
    data_dir: Path = Path("data")
    retention_days: int = Field(30, ge=1)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "incidents.db"

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PPE_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
        yaml_file=str(DEFAULT_CONFIG_PATH),
    )

    site_name: str = "Construction Site"
    log_level: str = "INFO"
    model: ModelSettings = Field(default_factory=ModelSettings)
    compliance: ComplianceSettings = Field(default_factory=ComplianceSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    notify: NotifySettings = Field(default_factory=NotifySettings)
    streams: StreamSettings = Field(default_factory=StreamSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = Path(os.environ.get("PPE_CONFIG", str(DEFAULT_CONFIG_PATH)))
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path),
            file_secret_settings,
        )

    def required_ppe_for(self, camera: CameraConfig | None) -> list[str]:
        if camera and camera.required_ppe:
            return camera.required_ppe
        return self.compliance.required_ppe


_lock = threading.Lock()


def config_path() -> Path:
    return Path(os.environ.get("PPE_CONFIG", str(DEFAULT_CONFIG_PATH)))


def load_settings() -> Settings:
    return Settings()


def _strip_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_secrets(v) for k, v in obj.items() if k not in SECRET_FIELDS}
    if isinstance(obj, list):
        return [_strip_secrets(v) for v in obj]
    return obj


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Persist non-secret settings to YAML (atomic write)."""
    path = path or config_path()
    data = _strip_secrets(settings.model_dump(mode="json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with _lock:
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        tmp.replace(path)
    return path
