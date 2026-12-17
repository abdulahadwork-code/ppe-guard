"""Outbound alert channels: e-mail (SMTP), Slack, generic webhook, Telegram.

Notifications are sent from a small thread pool so a slow SMTP server never
stalls video processing. Each send is retried with exponential backoff.
"""

from __future__ import annotations

import base64
import logging
import smtplib
import ssl
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from email.message import EmailMessage
from pathlib import Path
from typing import Callable

import requests

from ppe_guard.alerts import RateLimiter
from ppe_guard.classes import DISPLAY_NAMES
from ppe_guard.config import NotifySettings
from ppe_guard.storage import Incident

log = logging.getLogger(__name__)


def describe(inc: Incident, site: str) -> tuple[str, str]:
    items = ", ".join(DISPLAY_NAMES.get(v, v) for v in inc.violations)
    subject = f"[PPE ALERT] {site} / {inc.camera}: missing {items}"
    body = (
        f"PPE violation detected\n\n"
        f"Site:      {site}\n"
        f"Camera:    {inc.camera}\n"
        f"Zone:      {inc.zone}\n"
        f"Worker:    {inc.subject_id}\n"
        f"Missing:   {items}\n"
        f"Time:      {inc.when:%Y-%m-%d %H:%M:%S}\n"
        f"Incident:  {inc.id}\n"
    )
    return subject, body


class Notifier(ABC):
    name: str = "base"

    def __init__(self, cfg: NotifySettings, site: str):
        self.cfg = cfg
        self.site = site

    @abstractmethod
    def configured(self) -> bool: ...

    @abstractmethod
    def _send(self, inc: Incident, image: bytes | None) -> None: ...

    def send(self, inc: Incident, image: bytes | None) -> None:
        delay = 1.0
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                self._send(inc, image)
                return
            except Exception as e:
                if attempt == self.cfg.max_retries:
                    raise
                log.warning("%s notify attempt %d failed: %s; retrying in %.0fs", self.name, attempt, e, delay)
                time.sleep(delay)
                delay *= 2


class EmailNotifier(Notifier):
    name = "email"

    def configured(self) -> bool:
        c = self.cfg
        return c.email_enabled and bool(c.smtp_host and c.email_from and c.email_to)

    def _send(self, inc: Incident, image: bytes | None) -> None:
        c = self.cfg
        subject, body = describe(inc, self.site)
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, c.email_from, ", ".join(c.email_to)
        msg.set_content(body)
        if image:
            msg.add_attachment(image, maintype="image", subtype="jpeg", filename=f"incident_{inc.id}.jpg")
        with smtplib.SMTP(c.smtp_host, c.smtp_port, timeout=c.timeout_seconds) as s:
            if c.smtp_use_tls:
                s.starttls(context=ssl.create_default_context())
            if c.smtp_user:
                s.login(c.smtp_user, c.smtp_password.get_secret_value())
            s.send_message(msg)


class SlackNotifier(Notifier):
    name = "slack"

    def configured(self) -> bool:
        return self.cfg.slack_enabled and bool(self.cfg.slack_webhook_url.get_secret_value())

    def _send(self, inc: Incident, image: bytes | None) -> None:
        subject, body = describe(inc, self.site)
        payload = {
            "text": subject,
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": ":rotating_light: PPE violation"}},
                {"type": "section", "text": {"type": "mrkdwn", "text": f"```{body}```"}},
            ],
        }
        r = requests.post(self.cfg.slack_webhook_url.get_secret_value(), json=payload, timeout=self.cfg.timeout_seconds)
        r.raise_for_status()


class WebhookNotifier(Notifier):
    name = "webhook"

    def configured(self) -> bool:
        return self.cfg.webhook_enabled and bool(self.cfg.webhook_url.get_secret_value())

    def _send(self, inc: Incident, image: bytes | None) -> None:
        payload = {"event": "ppe_violation", "site": self.site, **inc.to_dict()}
        payload.pop("snapshot", None)
        if image:
            payload["snapshot_jpeg_base64"] = base64.b64encode(image).decode()
        r = requests.post(self.cfg.webhook_url.get_secret_value(), json=payload, timeout=self.cfg.timeout_seconds)
        r.raise_for_status()


class TelegramNotifier(Notifier):
    name = "telegram"

    def configured(self) -> bool:
        return self.cfg.telegram_enabled and bool(self.cfg.telegram_bot_token.get_secret_value() and self.cfg.telegram_chat_id)

    def _send(self, inc: Incident, image: bytes | None) -> None:
        token = self.cfg.telegram_bot_token.get_secret_value()
        subject, body = describe(inc, self.site)
        base = f"https://api.telegram.org/bot{token}"
        if image:
            r = requests.post(f"{base}/sendPhoto", data={"chat_id": self.cfg.telegram_chat_id, "caption": body[:1000]},
                              files={"photo": ("incident.jpg", image, "image/jpeg")}, timeout=self.cfg.timeout_seconds)
        else:
            r = requests.post(f"{base}/sendMessage", data={"chat_id": self.cfg.telegram_chat_id, "text": body},
                              timeout=self.cfg.timeout_seconds)
        r.raise_for_status()


ALL_NOTIFIERS: list[type[Notifier]] = [EmailNotifier, SlackNotifier, WebhookNotifier, TelegramNotifier]


class NotificationDispatcher:
    def __init__(self, cfg: NotifySettings, site: str, max_per_minute: int = 30,
                 on_sent: Callable[[str, list[str]], None] | None = None, max_workers: int = 4):
        self.notifiers = [n(cfg, site) for n in ALL_NOTIFIERS]
        self.limiter = RateLimiter(max_per_minute)
        self.on_sent = on_sent
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="notify")

    @property
    def active(self) -> list[Notifier]:
        return [n for n in self.notifiers if n.configured()]

    def dispatch(self, inc: Incident) -> Future | None:
        active = self.active
        if not active:
            return None
        if not self.limiter.allow():
            log.warning("Notification rate limit hit; incident %s stored but not sent", inc.id)
            return None
        image = Path(inc.snapshot).read_bytes() if inc.snapshot and Path(inc.snapshot).exists() else None
        return self._pool.submit(self._run, inc, image, active)

    def _run(self, inc: Incident, image: bytes | None, notifiers: list[Notifier]) -> list[str]:
        sent = []
        for n in notifiers:
            try:
                n.send(inc, image)
                sent.append(n.name)
            except Exception as e:
                log.error("Notification via %s failed for incident %s: %s", n.name, inc.id, e)
        if sent and self.on_sent:
            try:
                self.on_sent(inc.id, sent)
            except Exception:
                log.exception("on_sent callback failed")
        return sent

    def test(self, name: str) -> tuple[bool, str]:
        """Send a test message on one channel synchronously (used by the Settings page)."""
        n = next((x for x in self.notifiers if x.name == name), None)
        if n is None:
            return False, f"Unknown channel {name}"
        if not n.configured():
            return False, f"{name} is not enabled/configured"
        inc = Incident(camera="TEST", zone="Test", subject_id="T0", violations=["helmet"], confidence=0.99)
        try:
            n.send(inc, None)
            return True, f"Test message sent via {name}"
        except Exception as e:
            return False, f"{name} failed: {e}"

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=False)
