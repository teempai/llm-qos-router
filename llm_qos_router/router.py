#!/usr/bin/env python3
"""
llm-qos-router: Engine-agnostic OpenAI-compatible QoS & Capability Router.

Sits in front of one or more OpenAI-compatible inference servers (vLLM, llama.cpp,
MLX/vllm-mlx, exo, Ollama, SGLang, LiteLLM, or remote APIs) and provides:
  - 4-tier priority scheduling (P0 Realtime > P1 Interactive > P2 Background > P3 Batch)
  - Reserved P0 emergency slots + yield-to-interactive throttling with anti-starvation aging
  - Authoritative path-scoped lanes (/lanes/{lane}/v1/...) with priority floors,
    fail-closed capability allowlists, and optional per-lane API keys
  - Latest-wins superseding (X-Supersede-Key) on enabled lanes (cancels queued & in-flight)
  - End-to-end deadline enforcement (<prefix>-Deadline-Ms) without breaker poisoning
  - Tag-gated capability routing (backend tags + capability require_tags), enforced params,
    ordered failover, and half-open circuit breakers
  - Streaming SSE pass-through with shielded, guaranteed slot & connection cleanup
  - Bounded-cardinality live metrics (/admin/metrics) & hot reload (POST /admin/reload)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import hmac
import json
import logging
import math
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Awaitable, Callable

import anyio
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

logging.basicConfig(
    level=os.environ.get("ROUTER_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("llm_qos_router")

DEFAULT_CONFIG_PATH = Path(os.environ.get("ROUTER_CONFIG_PATH", "router.json"))
ROUTER_HOST = os.environ.get("ROUTER_HOST", "127.0.0.1")
ROUTER_PORT = int(os.environ.get("ROUTER_PORT", "4000"))

PRIORITY_LABELS = {0: "P0", 1: "P1", 2: "P2", 3: "P3"}
SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
SAFE_HEADER_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]{0,31}$")
BLOCKED_PROXY_BODY_KEYS = frozenset({
    "extra_body",
    "provider",
    "api_base",
    "base_url",
    "api_key",
    "mock_response",
    "custom_llm_provider",
    "fallbacks",
    "cache",
    "metadata",
})
MAX_ERROR_READ_BYTES = 65536
MAX_SSE_LINE_BUF_BYTES = 65536


def parse_priority(raw: str | int | None, default: int = 1) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return max(0, min(3, raw))
    s = str(raw).strip().upper()
    if not s:
        return default
    if s.startswith("P") and len(s) == 2 and s[1].isdigit():
        return max(0, min(3, int(s[1])))
    if s.isdigit():
        return max(0, min(3, int(s)))
    mapping = {
        "CRITICAL": 0,
        "REALTIME": 0,
        "HIGH": 1,
        "INTERACTIVE": 1,
        "NORMAL": 2,
        "BACKGROUND": 2,
        "LOW": 3,
        "BATCH": 3,
    }
    return mapping.get(s, default)


def _sanitize_token(raw: str | None) -> str:
    s = (raw or "").strip()
    return s if SAFE_TOKEN_RE.match(s) else ""


def _safe_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        n = int(val)
        return n if n > 0 else 0
    except (TypeError, ValueError):
        return 0


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    if not isinstance(usage, dict):
        return 0
    for key in ("cached_tokens", "prompt_cache_hit_tokens"):
        n = _safe_int(usage.get(key))
        if n > 0:
            return n
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return _safe_int(details.get("cached_tokens"))
    return 0


class SupersededError(Exception):
    """Raised when a newer request with the same X-Supersede-Key supersedes this request."""


class DeadlineExceededError(Exception):
    """Raised when a request's deadline expires before dispatch or completion."""


class QueueFullError(Exception):
    """Raised when a backend's priority queue is at capacity."""


class RouteRevokedError(Exception):
    """Raised when a backend is disabled/removed while a request was waiting in its queue."""


@dataclasses.dataclass
class BackendConfig:
    name: str
    base_url: str
    api_key_env: str = ""
    api_key_static: str = ""
    local: bool = False
    tags: frozenset[str] = frozenset()
    enabled: bool = True
    max_concurrency: int = 8
    p0_reserved_slots: int = 1
    background_max_concurrency: int = 4
    max_queue_depth: int = 64
    p0_reserved_queue: int = 16
    circuit_failure_threshold: int = 3
    circuit_cooldown_s: float = 20.0
    slo_ttft_ms: float = 5000.0
    notes: str = ""

    def resolve_api_key(self) -> str:
        if self.api_key_static:
            return self.api_key_static
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "").strip()
        return ""


@dataclasses.dataclass
class RouteTarget:
    backend: str
    model: str
    timeout_s: float | None = None


@dataclasses.dataclass
class CapabilityConfig:
    name: str
    routes: list[RouteTarget]
    description: str = ""
    expose_in_chat_models: bool = False
    require_tags: frozenset[str] = frozenset()
    default_priority: int = 1
    default_params: dict[str, Any] = dataclasses.field(default_factory=dict)
    enforced_params: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class LaneConfig:
    name: str
    priority: int = 1
    sub_priority: int = 10
    default_capability: str = ""
    allowed_capabilities: list[str] = dataclasses.field(default_factory=list)
    default_deadline_ms: int | None = None
    max_deadline_ms: int | None = None
    supersede_enabled: bool = False
    expose_chat_only: bool = False
    api_key_env: str = ""

    def resolve_api_key(self) -> str:
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "").strip()
        return ""


@dataclasses.dataclass
class SchedulerConfig:
    yield_p2_when_high_active: bool = True
    interactive_hold_ms: float = 250.0
    max_yield_hold_ms: float = 15000.0
    p3_max_concurrent_fraction: float = 0.5
    default_timeout_s: float = 300.0
    max_request_bytes: int = 10 * 1024 * 1024
    body_read_timeout_s: float = 15.0
    max_deadline_ms: int = 300000
    max_stream_duration_s: float = 600.0
    unscoped_v1_min_priority: int = 1
    allow_unscoped_v1_p0: bool = False
    accept_legacy_qos_headers: bool = False


@dataclasses.dataclass
class RouterConfig:
    version: int
    header_prefix: str
    priority_order: list[dict[str, Any]]
    scheduler: SchedulerConfig
    lanes: dict[str, LaneConfig]
    backends: dict[str, BackendConfig]
    capabilities: dict[str, CapabilityConfig]

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, allow_inline_api_key: bool = True) -> "RouterConfig":
        if not isinstance(raw, dict):
            raise ValueError("Router config root must be a JSON object")
        header_prefix = str(raw.get("header_prefix") or "X-QoS").strip().rstrip("-") or "X-QoS"
        if not SAFE_HEADER_PREFIX_RE.match(header_prefix):
            raise ValueError(f"Invalid header_prefix: {header_prefix!r}")
        sc_raw = raw.get("scheduler") or {}
        scheduler = SchedulerConfig(
            yield_p2_when_high_active=bool(sc_raw.get("yield_p2_when_high_active", True)),
            interactive_hold_ms=max(0.0, float(sc_raw.get("interactive_hold_ms", 250.0))),
            max_yield_hold_ms=max(100.0, float(sc_raw.get("max_yield_hold_ms", 15000.0))),
            p3_max_concurrent_fraction=max(0.1, min(1.0, float(sc_raw.get("p3_max_concurrent_fraction", 0.5)))),
            default_timeout_s=max(1.0, float(sc_raw.get("default_timeout_s", 300.0))),
            max_request_bytes=max(4096, int(sc_raw.get("max_request_bytes", 10 * 1024 * 1024))),
            body_read_timeout_s=max(1.0, float(sc_raw.get("body_read_timeout_s", 15.0))),
            max_deadline_ms=max(1000, int(sc_raw.get("max_deadline_ms", 300000))),
            max_stream_duration_s=max(10.0, float(sc_raw.get("max_stream_duration_s", 600.0))),
            unscoped_v1_min_priority=parse_priority(sc_raw.get("unscoped_v1_min_priority", 1), default=1),
            allow_unscoped_v1_p0=bool(sc_raw.get("allow_unscoped_v1_p0", False)),
            accept_legacy_qos_headers=bool(sc_raw.get("accept_legacy_qos_headers", False)),
        )
        lanes: dict[str, LaneConfig] = {}
        for lname, lraw in (raw.get("lanes") or {}).items():
            if not isinstance(lraw, dict):
                continue
            if not SAFE_TOKEN_RE.match(str(lname)):
                raise ValueError(f"Invalid lane name: {lname!r}")
            default_cap = str(lraw.get("default_capability") or "").strip()
            allowed_caps = [str(c).strip() for c in (lraw.get("allowed_capabilities") or []) if str(c).strip()]
            # Fail closed: if allowed_capabilities is omitted, restrict the lane to its default_capability
            if not allowed_caps and default_cap:
                allowed_caps = [default_cap]
            def_dl = int(lraw["default_deadline_ms"]) if lraw.get("default_deadline_ms") is not None else None
            max_dl = int(lraw["max_deadline_ms"]) if lraw.get("max_deadline_ms") is not None else def_dl
            lanes[lname] = LaneConfig(
                name=lname,
                priority=parse_priority(lraw.get("priority", 1), default=1),
                sub_priority=int(lraw.get("sub_priority", 10)),
                default_capability=default_cap,
                allowed_capabilities=allowed_caps,
                default_deadline_ms=def_dl,
                max_deadline_ms=max_dl,
                supersede_enabled=bool(lraw.get("supersede_enabled", False)),
                expose_chat_only=bool(lraw.get("expose_chat_only", False)),
                api_key_env=str(lraw.get("api_key_env") or "").strip(),
            )

        backends: dict[str, BackendConfig] = {}
        for bname, braw in (raw.get("backends") or {}).items():
            if not isinstance(braw, dict):
                continue
            if not SAFE_TOKEN_RE.match(str(bname)):
                raise ValueError(f"Invalid backend name: {bname!r}")
            base_url = str(braw.get("base_url") or "").rstrip("/")
            parsed_url = urllib.parse.urlsplit(base_url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
                raise ValueError(f"Backend '{bname}' has invalid base_url (must be http/https with host)")
            inline_key = str(braw.get("api_key") or "").strip()
            if inline_key and not allow_inline_api_key:
                raise ValueError(
                    f"Backend '{bname}' contains inline plaintext 'api_key'; use 'api_key_env' instead"
                )
            max_c = max(1, int(braw.get("max_concurrency", 8)))
            p0_res = max(0, min(max_c - 1, int(braw.get("p0_reserved_slots", 1)))) if max_c > 1 else 0
            bg_max = max(
                1,
                min(
                    max_c - p0_res if max_c > p0_res else 1,
                    int(braw.get("background_max_concurrency", max(1, max_c // 2))),
                ),
            )
            tags = frozenset(str(t).strip() for t in (braw.get("tags") or []) if str(t).strip())
            backends[bname] = BackendConfig(
                name=bname,
                base_url=base_url,
                api_key_env=str(braw.get("api_key_env") or "").strip(),
                api_key_static=inline_key,
                local=bool(braw.get("local", False)),
                tags=tags,
                enabled=bool(braw.get("enabled", True)),
                max_concurrency=max_c,
                p0_reserved_slots=p0_res,
                background_max_concurrency=bg_max,
                max_queue_depth=max(1, int(braw.get("max_queue_depth", 64))),
                p0_reserved_queue=max(0, int(braw.get("p0_reserved_queue", 16))),
                circuit_failure_threshold=max(1, int(braw.get("circuit_failure_threshold", 3))),
                circuit_cooldown_s=max(1.0, float(braw.get("circuit_cooldown_s", 20.0))),
                slo_ttft_ms=max(0.0, float(braw.get("slo_ttft_ms", 5000.0))),
                notes=str(braw.get("notes") or ""),
            )

        capabilities: dict[str, CapabilityConfig] = {}
        for cname, craw in (raw.get("capabilities") or {}).items():
            if not isinstance(craw, dict):
                continue
            if not SAFE_TOKEN_RE.match(str(cname)):
                raise ValueError(f"Invalid capability name: {cname!r}")
            routes: list[RouteTarget] = []
            for r in craw.get("routes") or []:
                if not isinstance(r, dict):
                    continue
                b = str(r.get("backend") or "").strip()
                m = str(r.get("model") or "").strip()
                if not b or not m:
                    continue
                t_s: float | None = None
                if r.get("timeout_s") is not None:
                    t_s = float(r["timeout_s"])
                    if not math.isfinite(t_s) or t_s <= 0.0:
                        raise ValueError(f"Invalid timeout_s for capability '{cname}' route '{b}'")
                routes.append(RouteTarget(backend=b, model=m, timeout_s=t_s))
            req_tags = frozenset(str(t).strip() for t in (craw.get("require_tags") or []) if str(t).strip())
            capabilities[cname] = CapabilityConfig(
                name=cname,
                routes=routes,
                description=str(craw.get("description") or ""),
                expose_in_chat_models=bool(craw.get("expose_in_chat_models", False)),
                require_tags=req_tags,
                default_priority=parse_priority(craw.get("default_priority", 1), default=1),
                default_params=dict(craw.get("default_params") or {}),
                enforced_params=dict(craw.get("enforced_params") or {}),
            )

        return cls(
            version=int(raw.get("version", 1)),
            header_prefix=header_prefix,
            priority_order=list(raw.get("priority_order") or []),
            scheduler=scheduler,
            lanes=lanes,
            backends=backends,
            capabilities=capabilities,
        )

    @classmethod
    def load_file(cls, path: Path) -> "RouterConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, allow_inline_api_key=False)


class CircuitBreaker:
    """Three-state circuit breaker (closed -> open -> single-probe half-open)."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 20.0):
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_s = max(1.0, cooldown_s)
        self.consecutive_failures = 0
        self.open_until_mono = 0.0
        self.half_open_probe_inflight = False
        self.last_error = ""
        self.total_trips = 0
        self.slo_breaches = 0

    def state(self, now: float | None = None) -> str:
        t = time.monotonic() if now is None else now
        if self.open_until_mono <= 0.0:
            return "closed"
        if t < self.open_until_mono:
            return "open"
        return "half_open"

    def is_open(self, now: float | None = None) -> bool:
        return self.state(now) == "open"

    def try_enter(self, now: float | None = None) -> tuple[bool, bool]:
        """Returns (allowed, is_half_open_probe)."""
        st = self.state(now)
        if st == "closed":
            return True, False
        if st == "open":
            return False, False
        # Half-open: permit exactly one probe request at a time to prevent thundering herd
        if self.half_open_probe_inflight:
            return False, False
        self.half_open_probe_inflight = True
        return True, True

    def finish_probe_neutral(self) -> None:
        self.half_open_probe_inflight = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.open_until_mono = 0.0
        self.half_open_probe_inflight = False
        self.last_error = ""

    def record_failure(self, err: str) -> bool:
        was_probe = self.half_open_probe_inflight
        self.half_open_probe_inflight = False
        self.consecutive_failures += 1
        self.last_error = str(err)[:80]
        if was_probe or self.consecutive_failures >= self.failure_threshold:
            self.open_until_mono = time.monotonic() + self.cooldown_s
            self.total_trips += 1
            return True
        return False

    def record_slo_breach(self) -> None:
        self.slo_breaches += 1

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        st = self.state(now)
        return {
            "state": st,
            "consecutive_failures": self.consecutive_failures,
            "open_remaining_s": round(max(0.0, self.open_until_mono - now), 2) if st == "open" else 0.0,
            "total_trips": self.total_trips,
            "slo_breaches": self.slo_breaches,
            "last_error": self.last_error,
        }


@dataclasses.dataclass
class _QueueWaiter:
    priority: int
    sub_priority: int
    seq: int
    enqueued_mono: float
    future: asyncio.Future
    entry: "RequestEntry"
    scheduler: "BackendScheduler"
    removed: bool = False


class RequestEntry:
    def __init__(
        self,
        *,
        priority: int,
        sub_priority: int,
        workload: str,
        capability: str,
        supersede_key: str = "",
        deadline_mono: float | None = None,
        prefix_key: str = "",
    ):
        self.priority = priority
        self.sub_priority = sub_priority
        self.workload = workload
        self.capability = capability
        self.supersede_key = supersede_key
        self.deadline_mono = deadline_mono
        self.prefix_key = prefix_key
        self.superseded = False
        self.cancel_event = asyncio.Event()
        self.active_waiter: _QueueWaiter | None = None
        self.inflight_task: asyncio.Task | None = None

    def remaining_s(self) -> float | None:
        if self.deadline_mono is None:
            return None
        return self.deadline_mono - time.monotonic()

    def trigger_supersede(self) -> None:
        self.superseded = True
        self.cancel_event.set()
        w = self.active_waiter
        if w is not None and not w.future.done():
            w.removed = True
            w.future.set_exception(SupersededError("Superseded by newer request"))
            w.scheduler._dispatch_ready()
        t = self.inflight_task
        if t is not None and not t.done():
            t.cancel()


class BackendScheduler:
    """Priority + yield-to-interactive + reserved-P0 slot scheduler for one backend."""

    def __init__(self, backend: BackendConfig, sched_cfg: SchedulerConfig):
        self.backend = backend
        self.sched_cfg = sched_cfg
        self.breaker = CircuitBreaker(
            failure_threshold=backend.circuit_failure_threshold,
            cooldown_s=backend.circuit_cooldown_s,
        )
        self._seq = 0
        self._waiters: list[_QueueWaiter] = []
        self._inflight: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        self._last_high_finish_mono: float = 0.0
        self._wake_handle: asyncio.TimerHandle | None = None
        self._wake_at_mono: float = 0.0

    def update_config(self, backend: BackendConfig, sched_cfg: SchedulerConfig) -> None:
        was_enabled = self.backend.enabled
        self.backend = backend
        self.sched_cfg = sched_cfg
        self.breaker.failure_threshold = backend.circuit_failure_threshold
        self.breaker.cooldown_s = backend.circuit_cooldown_s
        if was_enabled and not backend.enabled:
            self.evict_waiters("Backend disabled via config reload")
        else:
            self._dispatch_ready()

    def evict_waiters(self, reason: str) -> None:
        for w in list(self._waiters):
            w.removed = True
            if not w.future.done():
                w.future.set_exception(RouteRevokedError(reason))
        self._waiters.clear()

    @property
    def total_inflight(self) -> int:
        return sum(self._inflight.values())

    @property
    def queue_depth(self) -> int:
        return sum(1 for w in self._waiters if not w.removed and not w.future.done())

    def _non_p0_limit(self) -> int:
        if self.backend.max_concurrency <= 1:
            return 1
        return max(1, self.backend.max_concurrency - self.backend.p0_reserved_slots)

    def _p3_limit(self) -> int:
        return max(1, int(self.backend.background_max_concurrency * self.sched_cfg.p3_max_concurrent_fraction))

    def _can_admit(
        self, w: _QueueWaiter, now: float, *, has_p0_waiting: bool, has_high_waiting: bool
    ) -> tuple[bool, float | None]:
        total = self.total_inflight
        if total >= self.backend.max_concurrency:
            return False, None

        if w.priority == 0:
            return True, None

        non_p0_lim = self._non_p0_limit()
        if total >= non_p0_lim:
            return False, None

        if has_p0_waiting:
            return False, None

        if w.priority == 1:
            return True, None

        if has_high_waiting:
            return False, None

        bg_inflight = self._inflight[2] + self._inflight[3]
        if bg_inflight >= self.backend.background_max_concurrency:
            return False, None

        if w.priority == 3 and self._inflight[3] >= self._p3_limit():
            return False, None

        if self.sched_cfg.yield_p2_when_high_active:
            waited_ms = (now - w.enqueued_mono) * 1000.0
            starved = waited_ms >= self.sched_cfg.max_yield_hold_ms
            if not starved:
                high_inflight = self._inflight[0] + self._inflight[1]
                if high_inflight > 0:
                    wake_in = max(0.01, (self.sched_cfg.max_yield_hold_ms - waited_ms) / 1000.0)
                    return False, wake_in
                if self._last_high_finish_mono > 0.0 and self.sched_cfg.interactive_hold_ms > 0:
                    elapsed_ms = (now - self._last_high_finish_mono) * 1000.0
                    if elapsed_ms < self.sched_cfg.interactive_hold_ms:
                        wake_in = max(0.005, (self.sched_cfg.interactive_hold_ms - elapsed_ms) / 1000.0)
                        return False, wake_in
        return True, None

    def _schedule_wake(self, delay_s: float) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = max(0.005, delay_s)
        target_mono = time.monotonic() + delay
        if self._wake_handle is not None and not self._wake_handle.cancelled():
            if self._wake_at_mono <= target_mono:
                return
            self._wake_handle.cancel()
        self._wake_at_mono = target_mono
        self._wake_handle = loop.call_later(delay, self._on_wake)

    def _on_wake(self) -> None:
        self._wake_handle = None
        self._wake_at_mono = 0.0
        self._dispatch_ready()

    def _dispatch_ready(self) -> None:
        self._waiters = [w for w in self._waiters if not w.removed and not w.future.done()]
        if not self._waiters:
            return
        self._waiters.sort(key=lambda x: (x.priority, x.sub_priority, x.seq))
        now = time.monotonic()
        earliest_wake: float | None = None

        while self._waiters:
            has_p0 = any(w.priority == 0 for w in self._waiters)
            has_high = any(w.priority <= 1 for w in self._waiters)
            admitted_idx: int | None = None
            for idx, w in enumerate(self._waiters):
                ok, wake_in = self._can_admit(w, now, has_p0_waiting=has_p0, has_high_waiting=has_high)
                if ok:
                    admitted_idx = idx
                    break
                if wake_in is not None:
                    if earliest_wake is None or wake_in < earliest_wake:
                        earliest_wake = wake_in
            if admitted_idx is None:
                break
            chosen = self._waiters.pop(admitted_idx)
            chosen.removed = True
            self._inflight[chosen.priority] += 1
            chosen.future.set_result(True)

        if earliest_wake is not None and self._waiters:
            self._schedule_wake(earliest_wake)

    async def acquire(self, entry: RequestEntry) -> float:
        """Acquire a concurrency slot according to priority & yield rules. Returns queue wait in ms."""
        if entry.superseded:
            raise SupersededError("Superseded before queueing")
        rem = entry.remaining_s()
        if rem is not None and rem <= 0.0:
            raise DeadlineExceededError("Deadline expired before queueing")

        t0 = time.monotonic()
        has_p0 = any(not w.removed and not w.future.done() and w.priority == 0 for w in self._waiters)
        has_high = any(not w.removed and not w.future.done() and w.priority <= 1 for w in self._waiters)
        has_ahead = any(
            not w.removed and not w.future.done() and (w.priority, w.sub_priority) <= (entry.priority, entry.sub_priority)
            for w in self._waiters
        )
        probe = _QueueWaiter(
            priority=entry.priority,
            sub_priority=entry.sub_priority,
            seq=self._seq,
            enqueued_mono=t0,
            future=asyncio.get_running_loop().create_future(),
            entry=entry,
            scheduler=self,
        )
        if not has_ahead:
            ok, wake_in = self._can_admit(probe, t0, has_p0_waiting=has_p0, has_high_waiting=has_high)
            if ok:
                self._inflight[entry.priority] += 1
                return 0.0
            if wake_in is not None:
                self._schedule_wake(wake_in)

        # Enforce bounded queue depth (with reserved P0 headroom & priority eviction of lower-priority waiters)
        q_limit = self.backend.max_queue_depth + (self.backend.p0_reserved_queue if entry.priority == 0 else 0)
        if self.queue_depth >= q_limit:
            # Find the lowest-priority (and newest within that priority) active waiter strictly lower than entry
            evict_cand: _QueueWaiter | None = None
            for w in self._waiters:
                if w.removed or w.future.done():
                    continue
                if w.priority > entry.priority:
                    if evict_cand is None or (w.priority, w.sub_priority, w.seq) > (
                        evict_cand.priority,
                        evict_cand.sub_priority,
                        evict_cand.seq,
                    ):
                        evict_cand = w
            if evict_cand is not None:
                evict_cand.removed = True
                evict_cand.future.set_exception(
                    QueueFullError(f"Evicted from '{self.backend.name}' queue by higher-priority request")
                )
            else:
                raise QueueFullError(f"Backend '{self.backend.name}' queue is full ({q_limit})")

        self._seq += 1
        probe.seq = self._seq
        entry.active_waiter = probe
        self._waiters.append(probe)
        self._dispatch_ready()
        if probe.future.done():
            entry.active_waiter = None
            probe.future.result()
            return round((time.monotonic() - t0) * 1000.0, 2)

        try:
            if rem is not None:
                await asyncio.wait_for(asyncio.shield(probe.future), timeout=max(0.001, rem))
            else:
                await probe.future
        except asyncio.TimeoutError:
            probe.removed = True
            if probe.future.done() and not probe.future.cancelled():
                try:
                    if probe.future.result():
                        self.release(entry.priority, executed=False)
                except Exception:
                    pass
            elif not probe.future.done():
                probe.future.cancel()
            self._dispatch_ready()
            raise DeadlineExceededError("Deadline expired while waiting in QoS queue")
        except asyncio.CancelledError:
            probe.removed = True
            if probe.future.done() and not probe.future.cancelled():
                try:
                    if probe.future.result():
                        self.release(entry.priority, executed=False)
                except Exception:
                    pass
            elif not probe.future.done():
                probe.future.cancel()
            self._dispatch_ready()
            raise
        finally:
            if entry.active_waiter is probe:
                entry.active_waiter = None

        return round((time.monotonic() - t0) * 1000.0, 2)

    def release(self, priority: int, *, executed: bool = True) -> None:
        self._inflight[priority] = max(0, self._inflight[priority] - 1)
        if executed and priority <= 1:
            self._last_high_finish_mono = time.monotonic()
        self._dispatch_ready()

    def snapshot(self) -> dict[str, Any]:
        queued_by_p = {PRIORITY_LABELS[p]: 0 for p in range(4)}
        for w in self._waiters:
            if not w.removed and not w.future.done():
                queued_by_p[PRIORITY_LABELS[w.priority]] += 1
        return {
            "enabled": self.backend.enabled,
            "local": self.backend.local,
            "tags": sorted(self.backend.tags),
            "max_concurrency": self.backend.max_concurrency,
            "p0_reserved_slots": self.backend.p0_reserved_slots,
            "background_max_concurrency": self.backend.background_max_concurrency,
            "max_queue_depth": self.backend.max_queue_depth,
            "inflight_total": self.total_inflight,
            "inflight_by_priority": {PRIORITY_LABELS[p]: self._inflight[p] for p in range(4)},
            "queued_total": self.queue_depth,
            "queued_by_priority": queued_by_p,
            "circuit_breaker": self.breaker.snapshot(),
        }


class MetricsBucket:
    def __init__(self, maxlen: int = 200):
        self.requests = 0
        self.completed = 0
        self.errors = 0
        self.superseded = 0
        self.deadline_expired = 0
        self.queue_rejected = 0
        self.failovers = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.queue_ms: collections.deque[float] = collections.deque(maxlen=maxlen)
        self.ttft_ms: collections.deque[float] = collections.deque(maxlen=maxlen)
        self.total_ms: collections.deque[float] = collections.deque(maxlen=maxlen)

    def snapshot(self) -> dict[str, Any]:
        q_list = list(self.queue_ms)
        t_list = list(self.ttft_ms)
        tot_list = list(self.total_ms)
        cache_rate = (
            round(100.0 * self.cached_tokens / self.prompt_tokens, 2)
            if self.prompt_tokens > 0
            else None
        )
        return {
            "requests": self.requests,
            "completed": self.completed,
            "errors": self.errors,
            "superseded": self.superseded,
            "deadline_expired": self.deadline_expired,
            "queue_rejected": self.queue_rejected,
            "failovers": self.failovers,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_pct": cache_rate,
            "queue_ms_p50": _percentile(q_list, 50),
            "queue_ms_p95": _percentile(q_list, 95),
            "ttft_ms_p50": _percentile(t_list, 50),
            "ttft_ms_p95": _percentile(t_list, 95),
            "total_ms_p50": _percentile(tot_list, 50),
            "total_ms_p95": _percentile(tot_list, 95),
        }


class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees idempotent async cleanup even on pre-iteration disconnect."""

    def __init__(self, *args: Any, on_cleanup: Callable[[], Awaitable[None]], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._on_cleanup = on_cleanup

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._on_cleanup()


class InferenceQoSRouter:
    """Stateful engine managing backends, capability routing, superseding, and telemetry."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        config_path: Path | None = None,
        api_key: str = "",
        admin_api_key: str = "",
        allow_unauthenticated: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.config = config
        self.config_path = config_path
        self.api_key = api_key
        # Never silently fall back to client api_key for admin endpoints!
        self.admin_api_key = admin_api_key
        self.allow_unauthenticated = allow_unauthenticated
        self.started_at = time.time()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
            follow_redirects=False,
        )
        self._reload_lock = asyncio.Lock()
        self.schedulers: dict[str, BackendScheduler] = {}
        self._sync_schedulers()
        self._active_supersede: dict[tuple[str, str], RequestEntry] = {}
        self.metrics_by_priority: dict[str, MetricsBucket] = {
            PRIORITY_LABELS[p]: MetricsBucket() for p in range(4)
        }
        self.metrics_by_workload: dict[str, MetricsBucket] = {}
        self.metrics_by_capability: dict[str, MetricsBucket] = {}
        self.metrics_by_backend: dict[str, MetricsBucket] = {}

    def _hdr_name(self, suffix: str) -> str:
        return f"{self.config.header_prefix}-{suffix}"

    def _get_prefixed_header(self, headers: Any, suffix: str) -> str:
        val = headers.get(self._hdr_name(suffix).lower())
        if val is not None:
            return str(val).strip()
        if self.config.scheduler.accept_legacy_qos_headers and self.config.header_prefix.lower() != "x-qos":
            fallback = headers.get(f"x-qos-{suffix}".lower())
            if fallback is not None:
                return str(fallback).strip()
        return ""

    def _sync_schedulers(self) -> None:
        for bname, bcfg in self.config.backends.items():
            if bname in self.schedulers:
                self.schedulers[bname].update_config(bcfg, self.config.scheduler)
            else:
                self.schedulers[bname] = BackendScheduler(bcfg, self.config.scheduler)
        for stale in list(self.schedulers.keys()):
            if stale not in self.config.backends:
                self.schedulers[stale].evict_waiters("Backend removed via config reload")
                del self.schedulers[stale]

    def load_config_from_disk(self) -> RouterConfig:
        if not self.config_path or not self.config_path.is_file():
            raise RuntimeError("Router config_path is not configured or missing")
        return RouterConfig.load_file(self.config_path)

    def apply_config(self, new_cfg: RouterConfig) -> dict[str, Any]:
        """Must be called on the event-loop thread so scheduler/future mutations are thread-safe."""
        self.config = new_cfg
        self._sync_schedulers()
        log.info(
            "Reloaded router config (backends=%d, capabilities=%d)",
            len(self.config.backends),
            len(self.config.capabilities),
        )
        return {
            "status": "reloaded",
            "backends": list(self.config.backends.keys()),
            "enabled_backends": [k for k, b in self.config.backends.items() if b.enabled],
            "capabilities": list(self.config.capabilities.keys()),
        }

    def reload_from_disk(self) -> dict[str, Any]:
        return self.apply_config(self.load_config_from_disk())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _bucket(self, store: dict[str, MetricsBucket], key: str) -> MetricsBucket:
        b = store.get(key)
        if b is None:
            b = MetricsBucket()
            store[key] = b
        return b

    def _metric_workload_key(self, workload: str) -> str:
        if workload in self.config.lanes or workload == "default":
            return workload
        return "other"

    def _record_event(
        self,
        *,
        priority: int,
        workload: str,
        capability: str,
        backend: str | None = None,
        started: bool = False,
        completed: bool = False,
        error: bool = False,
        superseded: bool = False,
        deadline_expired: bool = False,
        queue_rejected: bool = False,
        failover: bool = False,
        queue_ms: float | None = None,
        ttft_ms: float | None = None,
        total_ms: float | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        targets = [
            self._bucket(self.metrics_by_priority, PRIORITY_LABELS[priority]),
            self._bucket(self.metrics_by_workload, self._metric_workload_key(workload)),
            self._bucket(self.metrics_by_capability, capability),
        ]
        if backend:
            targets.append(self._bucket(self.metrics_by_backend, backend))
        for m in targets:
            if started:
                m.requests += 1
            if completed:
                m.completed += 1
            if error:
                m.errors += 1
            if superseded:
                m.superseded += 1
            if deadline_expired:
                m.deadline_expired += 1
            if queue_rejected:
                m.queue_rejected += 1
            if failover:
                m.failovers += 1
            if queue_ms is not None:
                m.queue_ms.append(queue_ms)
            if ttft_ms is not None:
                m.ttft_ms.append(ttft_ms)
            if total_ms is not None:
                m.total_ms.append(total_ms)
            if isinstance(usage, dict):
                m.prompt_tokens += _safe_int(usage.get("prompt_tokens"))
                m.completion_tokens += _safe_int(usage.get("completion_tokens"))
                m.cached_tokens += _extract_cached_tokens(usage)

    def _extract_bearer(self, request: Request) -> str:
        auth = request.headers.get("authorization", "")
        return auth[7:].strip() if auth.lower().startswith("bearer ") else ""

    def _check_bearer(self, request: Request, expected: str) -> bool:
        if not expected:
            return False
        token = self._extract_bearer(request)
        if not token:
            return False
        try:
            return hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))
        except (TypeError, ValueError):
            return False

    def check_auth(self, request: Request, lane: LaneConfig | None = None) -> bool:
        if lane is not None and lane.api_key_env:
            # Fail closed: a lane that declares api_key_env NEVER falls back to the global client key
            lane_key = lane.resolve_api_key()
            return self._check_bearer(request, lane_key)
        if self.allow_unauthenticated and not self.api_key:
            return True
        return self._check_bearer(request, self.api_key)

    def check_admin_auth(self, request: Request) -> tuple[bool, int]:
        if not self.admin_api_key:
            return False, 503
        return (True, 200) if self._check_bearer(request, self.admin_api_key) else (False, 401)

    def resolve_lane_and_capability(
        self,
        *,
        lane_name: str | None,
        headers: Any,
        requested_model: str,
    ) -> tuple[LaneConfig | None, str, int, int, CapabilityConfig | None, int | None, str | None]:
        path_lane = (lane_name or "").strip()
        if path_lane:
            if not SAFE_TOKEN_RE.match(path_lane) or path_lane not in self.config.lanes:
                return None, "other", 1, 10, None, 404, f"Unknown lane '{path_lane[:32]}'"
            lane = self.config.lanes[path_lane]
            workload = lane.name
            cap_override = _sanitize_token(self._get_prefixed_header(headers, "Capability"))
            cap_name = cap_override or requested_model.strip() or lane.default_capability
            cap = self.config.capabilities.get(cap_name)
            if lane.allowed_capabilities and cap_name not in lane.allowed_capabilities:
                return (
                    lane,
                    workload,
                    lane.priority,
                    lane.sub_priority,
                    None,
                    403,
                    f"Capability '{cap_name}' is not permitted on lane '{lane.name}'",
                )
            default_prio = lane.priority
            default_sub = lane.sub_priority
            prio_floor = lane.priority
        else:
            # Unscoped /v1/*: never allow header spoofing into P0 lanes, keyed lanes, or arbitrary capability overrides
            lane = None
            hdr_workload = _sanitize_token(self._get_prefixed_header(headers, "Workload"))
            hdr_lane = self.config.lanes.get(hdr_workload) if hdr_workload else None
            if (
                hdr_lane is not None
                and not hdr_lane.api_key_env
                and (hdr_lane.priority > 0 or self.config.scheduler.allow_unscoped_v1_p0)
            ):
                lane = hdr_lane
                workload = hdr_lane.name
            else:
                workload = "default"

            cap_name = requested_model.strip() or (lane.default_capability if lane else "")
            cap = self.config.capabilities.get(cap_name)
            if cap is not None and cap.default_priority == 0 and not self.config.scheduler.allow_unscoped_v1_p0:
                return (
                    lane,
                    workload,
                    1,
                    10,
                    None,
                    403,
                    f"P0 capability '{cap_name}' must be invoked via its authorized /lanes/{{lane}}/v1 endpoint",
                )
            if lane and lane.allowed_capabilities and cap_name not in lane.allowed_capabilities:
                return (
                    lane,
                    workload,
                    lane.priority,
                    lane.sub_priority,
                    None,
                    403,
                    f"Capability '{cap_name}' is not permitted on lane '{lane.name}'",
                )
            min_v1 = self.config.scheduler.unscoped_v1_min_priority
            default_prio = max(min_v1, lane.priority if lane else (cap.default_priority if cap else min_v1))
            default_sub = lane.sub_priority if lane else (default_prio * 10 + 5)
            prio_floor = default_prio

        prio_hdr = self._get_prefixed_header(headers, "Priority")
        requested_prio = parse_priority(prio_hdr or None, default=default_prio)
        priority = max(prio_floor, requested_prio)
        sub_priority = default_sub if priority == default_prio else (priority * 10)
        return lane, workload, priority, sub_priority, cap, None, None

    def _route_eligible(self, cap: CapabilityConfig, backend: BackendConfig) -> bool:
        if not backend.enabled:
            return False
        if cap.require_tags and not cap.require_tags.issubset(backend.tags):
            return False
        return True

    def select_routes(self, cap: CapabilityConfig) -> list[tuple[RouteTarget, BackendScheduler]]:
        now = time.monotonic()
        closed_routes: list[tuple[RouteTarget, BackendScheduler]] = []
        half_open_routes: list[tuple[RouteTarget, BackendScheduler]] = []
        for rt in cap.routes:
            sched = self.schedulers.get(rt.backend)
            if not sched or not self._route_eligible(cap, sched.backend):
                continue
            st = sched.breaker.state(now)
            if st == "closed":
                closed_routes.append((rt, sched))
            elif st == "half_open" and not sched.breaker.half_open_probe_inflight:
                half_open_routes.append((rt, sched))
            # Open circuits are skipped (fail fast with 503 if all circuits are open!)
        return closed_routes + half_open_routes

    def list_models_payload(self, lane_name: str | None = None) -> tuple[int, dict[str, Any]]:
        lane: LaneConfig | None = None
        if lane_name is not None:
            lname = lane_name.strip()
            if not SAFE_TOKEN_RE.match(lname) or lname not in self.config.lanes:
                return 404, {"error": {"message": f"Unknown lane '{lname[:32]}'", "type": "invalid_request_error"}}
            lane = self.config.lanes[lname]
        chat_only = bool(lane and lane.expose_chat_only)
        items = []
        now_i = int(time.time())
        for cname, cap in self.config.capabilities.items():
            if chat_only and not cap.expose_in_chat_models:
                continue
            if lane and lane.allowed_capabilities and cname not in lane.allowed_capabilities:
                continue
            if lane is None and cap.default_priority == 0 and not self.config.scheduler.allow_unscoped_v1_p0:
                continue
            active_routes = [
                rt for rt in cap.routes
                if (rt.backend in self.schedulers and self._route_eligible(cap, self.schedulers[rt.backend].backend))
            ]
            if not active_routes:
                continue
            items.append({
                "id": cname,
                "object": "model",
                "created": now_i,
                "owned_by": f"qos-router:{active_routes[0].backend}",
            })
        return 200, {"object": "list", "data": items}

    def capabilities_payload(self) -> dict[str, Any]:
        caps = {}
        for cname, cap in self.config.capabilities.items():
            routes_info = []
            for rt in cap.routes:
                sched = self.schedulers.get(rt.backend)
                routes_info.append({
                    "backend": rt.backend,
                    "model": rt.model,
                    "timeout_s": rt.timeout_s,
                    "enabled": bool(sched and sched.backend.enabled),
                    "local": bool(sched and sched.backend.local),
                    "tags": sorted(sched.backend.tags) if sched else [],
                    "eligible": bool(sched and self._route_eligible(cap, sched.backend)),
                    "circuit_state": sched.breaker.snapshot()["state"] if sched else "missing",
                })
            caps[cname] = {
                "description": cap.description,
                "expose_in_chat_models": cap.expose_in_chat_models,
                "require_tags": sorted(cap.require_tags),
                "default_priority": PRIORITY_LABELS[cap.default_priority],
                "routes": routes_info,
            }
        return {
            "version": self.config.version,
            "header_prefix": self.config.header_prefix,
            "priority_order": self.config.priority_order,
            "lanes": {
                k: {
                    "priority": PRIORITY_LABELS[v.priority],
                    "sub_priority": v.sub_priority,
                    "default_capability": v.default_capability,
                    "allowed_capabilities": v.allowed_capabilities,
                    "default_deadline_ms": v.default_deadline_ms,
                    "supersede_enabled": v.supersede_enabled,
                }
                for k, v in self.config.lanes.items()
            },
            "capabilities": caps,
        }

    def metrics_payload(self) -> dict[str, Any]:
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "scheduler": dataclasses.asdict(self.config.scheduler),
            "active_supersede_count": len(self._active_supersede),
            "backends": {k: s.snapshot() for k, s in self.schedulers.items()},
            "by_priority": {k: m.snapshot() for k, m in self.metrics_by_priority.items()},
            "by_workload": {k: m.snapshot() for k, m in self.metrics_by_workload.items()},
            "by_capability": {k: m.snapshot() for k, m in self.metrics_by_capability.items()},
            "by_backend": {k: m.snapshot() for k, m in self.metrics_by_backend.items()},
        }

    def _register_supersede(self, entry: RequestEntry) -> None:
        key = entry.supersede_key
        if not key:
            return
        scoped = (entry.workload, key)
        prev = self._active_supersede.get(scoped)
        if prev is not None and prev is not entry:
            log.info("Superseding stale request (workload=%s)", prev.workload)
            prev.trigger_supersede()
        self._active_supersede[scoped] = entry

    def _unregister_supersede(self, entry: RequestEntry) -> None:
        key = entry.supersede_key
        if not key:
            return
        scoped = (entry.workload, key)
        if self._active_supersede.get(scoped) is entry:
            del self._active_supersede[scoped]

    def _build_response_headers(
        self,
        *,
        backend: str,
        resolved_model: str,
        capability: str,
        priority: int,
        workload: str,
        queue_ms: float,
        is_local: bool,
        ttft_ms: float | None = None,
    ) -> dict[str, str]:
        hdrs = {
            self._hdr_name("Backend"): backend,
            self._hdr_name("Resolved-Model"): resolved_model,
            self._hdr_name("Capability"): capability,
            self._hdr_name("Priority"): PRIORITY_LABELS[priority],
            self._hdr_name("Workload"): workload,
            self._hdr_name("Queue-Ms"): str(int(round(queue_ms))),
            self._hdr_name("Local"): "1" if is_local else "0",
        }
        if ttft_ms is not None:
            hdrs[self._hdr_name("TTFT-Ms")] = str(int(round(ttft_ms)))
        return hdrs

    async def _read_bounded_json(self, request: Request) -> tuple[dict[str, Any] | None, Response | None]:
        max_bytes = self.config.scheduler.max_request_bytes
        raw_cl = request.headers.get("content-length")
        if raw_cl is not None:
            try:
                cl = int(raw_cl)
            except ValueError:
                return None, JSONResponse({"error": {"message": "Invalid Content-Length", "type": "invalid_request_error"}}, status_code=400)
            if cl < 0 or cl > max_bytes:
                return None, JSONResponse({"error": {"message": "Request body too large", "type": "invalid_request_error"}}, status_code=413 if cl > max_bytes else 400)

        chunks: list[bytes] = []
        total = 0

        async def _consume() -> bytes:
            nonlocal total
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_bytes:
                    raise OverflowError("Request body exceeds max_request_bytes")
                chunks.append(chunk)
            return b"".join(chunks)

        try:
            raw_bytes = await asyncio.wait_for(_consume(), timeout=self.config.scheduler.body_read_timeout_s)
        except OverflowError:
            return None, JSONResponse({"error": {"message": "Request body too large", "type": "invalid_request_error"}}, status_code=413)
        except asyncio.TimeoutError:
            return None, JSONResponse({"error": {"message": "Timed out reading request body", "type": "timeout_error"}}, status_code=408)

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            return None, JSONResponse({"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}}, status_code=400)
        if not isinstance(parsed, dict):
            return None, JSONResponse({"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}}, status_code=400)
        return parsed, None

    @staticmethod
    def _validate_endpoint_payload(endpoint_suffix: str, body: dict[str, Any]) -> str | None:
        if endpoint_suffix == "/chat/completions":
            if not isinstance(body.get("messages"), list) or not body["messages"]:
                return "'messages' must be a non-empty list"
        elif endpoint_suffix == "/completions":
            if "prompt" not in body:
                return "'prompt' is required"
        elif endpoint_suffix == "/embeddings":
            if "input" not in body:
                return "'input' is required"
        return None

    async def handle_openai_post(
        self,
        request: Request,
        endpoint_suffix: str,
        lane_name: str | None = None,
    ) -> Response:
        # Resolve lane early for per-lane auth enforcement before buffering body
        path_lane_obj: LaneConfig | None = None
        if lane_name is not None:
            lname = lane_name.strip()
            if not SAFE_TOKEN_RE.match(lname) or lname not in self.config.lanes:
                if not self.check_auth(request):
                    return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
                return JSONResponse(
                    {"error": {"message": f"Unknown lane '{lname[:32]}'", "type": "invalid_request_error", "code": "unknown_lane"}},
                    status_code=404,
                )
            path_lane_obj = self.config.lanes[lname]

        if not self.check_auth(request, lane=path_lane_obj):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)

        body, err_resp = await self._read_bounded_json(request)
        if err_resp is not None or body is None:
            return err_resp  # type: ignore[return-value]

        req_model = str(body.get("model") or "").strip()
        lane, workload, priority, sub_priority, cap, policy_code, policy_err = self.resolve_lane_and_capability(
            lane_name=lane_name,
            headers=request.headers,
            requested_model=req_model,
        )
        if policy_err is not None:
            return JSONResponse(
                {
                    "error": {
                        "message": policy_err,
                        "type": "permission_error" if policy_code == 403 else "invalid_request_error",
                        "code": "capability_not_allowed_on_lane" if policy_code == 403 else "unknown_lane",
                    }
                },
                status_code=policy_code or 403,
            )
        if cap is None:
            return JSONResponse(
                {
                    "error": {
                        "message": f"Unknown model/capability '{req_model[:64]}'. Check /v1/capabilities.",
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                    }
                },
                status_code=404,
            )

        val_err = self._validate_endpoint_payload(endpoint_suffix, body)
        if val_err is not None:
            return JSONResponse(
                {"error": {"message": val_err, "type": "invalid_request_error"}},
                status_code=400,
            )

        routes = self.select_routes(cap)
        if not routes:
            return JSONResponse(
                {
                    "error": {
                        "message": f"No eligible healthy backend available for capability '{cap.name}'",
                        "type": "service_unavailable",
                        "code": "no_backend",
                    }
                },
                status_code=503,
            )

        # Deadline parsing: malformed values fall back to lane default; strictly clamped to lane/global ceiling
        raw_dl = self._get_prefixed_header(request.headers, "Deadline-Ms")
        deadline_ms: int | None = None
        if raw_dl:
            try:
                parsed_dl = int(raw_dl)
                if parsed_dl > 0:
                    deadline_ms = max(50, min(parsed_dl, self.config.scheduler.max_deadline_ms))
            except ValueError:
                deadline_ms = None
        if deadline_ms is None and lane and lane.default_deadline_ms:
            deadline_ms = lane.default_deadline_ms
        if deadline_ms is not None and lane and lane.max_deadline_ms:
            deadline_ms = min(deadline_ms, lane.max_deadline_ms)
        deadline_mono = (time.monotonic() + (deadline_ms / 1000.0)) if deadline_ms else None

        # Only honor X-Supersede-Key on explicit path-scoped lanes with supersede_enabled=True
        raw_supersede = _sanitize_token(request.headers.get("x-supersede-key"))
        supersede_key = raw_supersede if (path_lane_obj is not None and path_lane_obj.supersede_enabled) else ""
        prefix_key = _sanitize_token(self._get_prefixed_header(request.headers, "Prefix-Key"))

        entry = RequestEntry(
            priority=priority,
            sub_priority=sub_priority,
            workload=workload,
            capability=cap.name,
            supersede_key=supersede_key,
            deadline_mono=deadline_mono,
            prefix_key=prefix_key,
        )
        self._register_supersede(entry)
        self._record_event(priority=priority, workload=workload, capability=cap.name, started=True)

        # Strip privileged proxy override keys, apply default_params, then unconditionally apply enforced_params
        base_payload = {k: v for k, v in body.items() if k not in BLOCKED_PROXY_BODY_KEYS}
        for pk, pv in cap.default_params.items():
            base_payload.setdefault(pk, pv)
        for pk, pv in cap.enforced_params.items():
            base_payload[pk] = pv

        is_stream = bool(base_payload.get("stream", False)) and endpoint_suffix in ("/chat/completions", "/completions")
        if not is_stream and "stream" in base_payload:
            base_payload["stream"] = False
        req_start_mono = time.monotonic()
        handed_off = False

        last_err_status = 502
        last_err_msg = "All routes failed"
        attempt_idx = 0

        try:
            for rt, sched in routes:
                allowed, is_probe = sched.breaker.try_enter()
                if not allowed:
                    continue

                probe_resolved = False
                slot_acquired = False
                slot_handed_off = False
                slot_executed = False
                try:
                    if attempt_idx > 0:
                        self._record_event(
                            priority=priority,
                            workload=workload,
                            capability=cap.name,
                            backend=rt.backend,
                            failover=True,
                        )
                    attempt_idx += 1

                    if entry.superseded:
                        raise SupersededError("Request superseded")
                    rem_s = entry.remaining_s()
                    if rem_s is not None and rem_s <= 0.0:
                        raise DeadlineExceededError("Deadline expired before route attempt")

                    try:
                        queue_ms = await sched.acquire(entry)
                        slot_acquired = True
                    except QueueFullError:
                        self._record_event(
                            priority=priority,
                            workload=workload,
                            capability=cap.name,
                            backend=rt.backend,
                            queue_rejected=True,
                            total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
                        )
                        last_err_status = 429
                        last_err_msg = f"Queue full on '{rt.backend}'"
                        continue
                    except RouteRevokedError:
                        last_err_status = 503
                        last_err_msg = f"Backend '{rt.backend}' revoked during reload"
                        continue

                    # Re-check backend eligibility after waiting in queue (in case config reloaded)
                    if not self._route_eligible(cap, sched.backend):
                        last_err_status = 503
                        last_err_msg = f"Backend '{rt.backend}' no longer eligible"
                        continue
                    if entry.superseded:
                        raise SupersededError("Request superseded after queue")
                    rem_s = entry.remaining_s()
                    if rem_s is not None and rem_s <= 0.0:
                        raise DeadlineExceededError("Deadline expired after queue")

                    up_payload = dict(base_payload)
                    up_payload["model"] = rt.model
                    up_url = f"{sched.backend.base_url}{endpoint_suffix}"
                    up_headers = {"Content-Type": "application/json"}
                    up_key = sched.backend.resolve_api_key()
                    if up_key:
                        up_headers["Authorization"] = f"Bearer {up_key}"
                    # Only forward internal prefix/workload metadata to local backends
                    if sched.backend.local:
                        if prefix_key:
                            up_headers[self._hdr_name("Prefix-Key")] = prefix_key
                        up_headers[self._hdr_name("Priority")] = PRIORITY_LABELS[priority]
                        up_headers[self._hdr_name("Workload")] = workload

                    route_timeout = rt.timeout_s if rt.timeout_s is not None else self.config.scheduler.default_timeout_s
                    caller_clamped = rem_s is not None and rem_s < route_timeout
                    eff_timeout = max(0.05, rem_s) if caller_clamped and rem_s is not None else route_timeout
                    slot_executed = True

                    if not is_stream:
                        up_t0 = time.monotonic()
                        call_task = asyncio.create_task(
                            self._client.post(up_url, json=up_payload, headers=up_headers, timeout=eff_timeout)
                        )
                        entry.inflight_task = call_task
                        try:
                            r = await call_task
                        except asyncio.CancelledError:
                            call_task.cancel()
                            with anyio.CancelScope(shield=True):
                                try:
                                    await call_task
                                except BaseException:
                                    pass
                            if entry.superseded:
                                raise SupersededError("Superseded while awaiting upstream")
                            raise
                        finally:
                            if entry.inflight_task is call_task:
                                entry.inflight_task = None

                        ttft_ms = round((time.monotonic() - up_t0) * 1000.0, 2)
                        total_ms = round((time.monotonic() - req_start_mono) * 1000.0, 2)

                        if r.status_code == 429:
                            last_err_status = 429
                            last_err_msg = "HTTP 429"
                            continue

                        if r.status_code >= 500:
                            sched.breaker.record_failure(f"HTTP {r.status_code}")
                            probe_resolved = True
                            last_err_status = r.status_code
                            last_err_msg = f"HTTP {r.status_code}"
                            log.warning(
                                "Upstream %s returned HTTP %s for capability=%s (attempt %d/%d)",
                                rt.backend, r.status_code, cap.name, attempt_idx, len(routes),
                            )
                            continue

                        sched.breaker.record_success()
                        probe_resolved = True
                        if sched.backend.slo_ttft_ms > 0 and ttft_ms > sched.backend.slo_ttft_ms and priority <= 1:
                            sched.breaker.record_slo_breach()

                        usage: dict[str, Any] | None = None
                        try:
                            data = r.json()
                            if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                                usage = data["usage"]
                        except Exception:
                            data = None

                        self._record_event(
                            priority=priority,
                            workload=workload,
                            capability=cap.name,
                            backend=rt.backend,
                            completed=(r.status_code < 400),
                            error=(r.status_code >= 400),
                            queue_ms=queue_ms,
                            ttft_ms=ttft_ms,
                            total_ms=total_ms,
                            usage=usage,
                        )
                        resp_headers = self._build_response_headers(
                            backend=rt.backend,
                            resolved_model=rt.model,
                            capability=cap.name,
                            priority=priority,
                            workload=workload,
                            queue_ms=queue_ms,
                            is_local=sched.backend.local,
                            ttft_ms=ttft_ms,
                        )
                        if data is not None:
                            return JSONResponse(status_code=r.status_code, content=data, headers=resp_headers)
                        return PlainTextResponse(status_code=r.status_code, content=r.text[:MAX_ERROR_READ_BYTES], headers=resp_headers)

                    # Streaming SSE path
                    up_t0 = time.monotonic()
                    req_up = self._client.build_request(
                        "POST", up_url, json=up_payload, headers=up_headers, timeout=eff_timeout
                    )
                    send_task = asyncio.create_task(self._client.send(req_up, stream=True))
                    entry.inflight_task = send_task
                    try:
                        r = await send_task
                    except asyncio.CancelledError:
                        send_task.cancel()
                        with anyio.CancelScope(shield=True):
                            try:
                                maybe_r = await send_task
                                if isinstance(maybe_r, httpx.Response):
                                    await maybe_r.aclose()
                            except BaseException:
                                pass
                        if entry.superseded:
                            raise SupersededError("Superseded while connecting upstream")
                        raise
                    finally:
                        if entry.inflight_task is send_task:
                            entry.inflight_task = None

                    if r.status_code == 429:
                        await r.aclose()
                        last_err_status = 429
                        last_err_msg = "HTTP 429"
                        continue

                    if r.status_code >= 500:
                        await r.aclose()
                        sched.breaker.record_failure(f"HTTP {r.status_code}")
                        probe_resolved = True
                        last_err_status = r.status_code
                        last_err_msg = f"HTTP {r.status_code}"
                        continue

                    if r.status_code >= 400:
                        err_chunks: list[bytes] = []
                        err_len = 0
                        async for c in r.aiter_bytes():
                            take = c[: max(0, MAX_ERROR_READ_BYTES - err_len)]
                            if take:
                                err_chunks.append(take)
                                err_len += len(take)
                            if err_len >= MAX_ERROR_READ_BYTES:
                                break
                        await r.aclose()
                        sched.breaker.record_success()
                        probe_resolved = True
                        self._record_event(
                            priority=priority,
                            workload=workload,
                            capability=cap.name,
                            backend=rt.backend,
                            error=True,
                            queue_ms=queue_ms,
                            total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
                        )
                        return PlainTextResponse(
                            status_code=r.status_code,
                            content=b"".join(err_chunks).decode("utf-8", errors="replace"),
                            headers=self._build_response_headers(
                                backend=rt.backend,
                                resolved_model=rt.model,
                                capability=cap.name,
                                priority=priority,
                                workload=workload,
                                queue_ms=queue_ms,
                                is_local=sched.backend.local,
                            ),
                        )

                    sched.breaker.record_success()
                    probe_resolved = True
                    slot_handed_off = True
                    handed_off = True

                    stream_state: dict[str, Any] = {
                        "cleaned": False,
                        "first_chunk_ms": None,
                        "usage_seen": None,
                        "completed_ok": False,
                        "superseded_mid": False,
                        "deadline_mid": False,
                        "upstream_err": False,
                    }
                    max_stream_deadline = time.monotonic() + self.config.scheduler.max_stream_duration_s

                    async def _cleanup_stream() -> None:
                        if stream_state["cleaned"]:
                            return
                        stream_state["cleaned"] = True
                        sched.release(priority, executed=True)
                        self._unregister_supersede(entry)
                        try:
                            await r.aclose()
                        except Exception:
                            pass
                        self._record_event(
                            priority=priority,
                            workload=workload,
                            capability=cap.name,
                            backend=rt.backend,
                            completed=stream_state["completed_ok"],
                            superseded=stream_state["superseded_mid"],
                            deadline_expired=stream_state["deadline_mid"],
                            error=(
                                stream_state["upstream_err"]
                                or (
                                    not stream_state["completed_ok"]
                                    and not stream_state["superseded_mid"]
                                    and not stream_state["deadline_mid"]
                                )
                            ),
                            queue_ms=queue_ms,
                            ttft_ms=stream_state["first_chunk_ms"],
                            total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
                            usage=stream_state["usage_seen"],
                        )

                    async def _stream_body():
                        buf = ""
                        aiter = r.aiter_bytes()
                        try:
                            while True:
                                if entry.superseded:
                                    stream_state["superseded_mid"] = True
                                    break
                                if await request.is_disconnected():
                                    break
                                now_m = time.monotonic()
                                rem_stream = max_stream_deadline - now_m
                                rem_caller = entry.remaining_s()
                                eff_rem = min(rem_stream, rem_caller) if rem_caller is not None else rem_stream
                                if eff_rem <= 0.0:
                                    stream_state["deadline_mid"] = True
                                    break

                                next_chunk_task = asyncio.create_task(aiter.__anext__())
                                cancel_wait_task = asyncio.create_task(entry.cancel_event.wait())
                                try:
                                    done, pending = await asyncio.wait(
                                        {next_chunk_task, cancel_wait_task},
                                        timeout=eff_rem,
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                    for p in pending:
                                        p.cancel()
                                    if pending:
                                        await asyncio.gather(*pending, return_exceptions=True)
                                    if not done:
                                        stream_state["deadline_mid"] = True
                                        break
                                    if cancel_wait_task in done and entry.superseded:
                                        stream_state["superseded_mid"] = True
                                        break
                                    if next_chunk_task in done:
                                        try:
                                            chunk = next_chunk_task.result()
                                        except StopAsyncIteration:
                                            stream_state["completed_ok"] = True
                                            break
                                    else:
                                        continue
                                finally:
                                    for t in (next_chunk_task, cancel_wait_task):
                                        if not t.done():
                                            t.cancel()

                                if stream_state["first_chunk_ms"] is None and chunk:
                                    fc_ms = round((time.monotonic() - up_t0) * 1000.0, 2)
                                    stream_state["first_chunk_ms"] = fc_ms
                                    if (
                                        sched.backend.slo_ttft_ms > 0
                                        and fc_ms > sched.backend.slo_ttft_ms
                                        and priority <= 1
                                    ):
                                        sched.breaker.record_slo_breach()

                                yield chunk
                                buf += chunk.decode("utf-8", errors="ignore")
                                if len(buf) > MAX_SSE_LINE_BUF_BYTES:
                                    buf = buf[-MAX_SSE_LINE_BUF_BYTES:]
                                while "\n" in buf:
                                    line, buf = buf.split("\n", 1)
                                    line = line.strip()
                                    if line.startswith("data: ") and line != "data: [DONE]":
                                        try:
                                            obj = json.loads(line[6:])
                                            if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
                                                stream_state["usage_seen"] = obj["usage"]
                                        except Exception:
                                            pass
                        except httpx.HTTPError as exc:
                            stream_state["upstream_err"] = True
                            if not entry.superseded:
                                sched.breaker.record_failure(type(exc).__name__)
                        except asyncio.CancelledError:
                            pass
                        finally:
                            with anyio.CancelScope(shield=True):
                                await _cleanup_stream()

                    stream_hdrs = self._build_response_headers(
                        backend=rt.backend,
                        resolved_model=rt.model,
                        capability=cap.name,
                        priority=priority,
                        workload=workload,
                        queue_ms=queue_ms,
                        is_local=sched.backend.local,
                    )
                    stream_hdrs["Cache-Control"] = "no-cache"
                    return _GuardedStreamingResponse(
                        _stream_body(),
                        status_code=r.status_code,
                        media_type="text/event-stream",
                        headers=stream_hdrs,
                        on_cleanup=_cleanup_stream,
                    )
                except httpx.LocalProtocolError as exc:
                    self._record_event(
                        priority=priority,
                        workload=workload,
                        capability=cap.name,
                        error=True,
                        total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
                    )
                    return JSONResponse(
                        {"error": {"message": f"Invalid protocol request: {type(exc).__name__}", "type": "invalid_request_error"}},
                        status_code=400,
                    )
                except httpx.TimeoutException as exc:
                    if caller_clamped:
                        raise DeadlineExceededError("Caller deadline expired during upstream call")
                    sched.breaker.record_failure(type(exc).__name__)
                    probe_resolved = True
                    last_err_status = 504
                    last_err_msg = type(exc).__name__
                    log.warning(
                        "Upstream %s timeout (%s) for capability=%s (attempt %d/%d)",
                        rt.backend, type(exc).__name__, cap.name, attempt_idx, len(routes),
                    )
                    continue
                except httpx.TransportError as exc:
                    sched.breaker.record_failure(type(exc).__name__)
                    probe_resolved = True
                    last_err_status = 502
                    last_err_msg = type(exc).__name__
                    log.warning(
                        "Upstream %s transport error (%s) for capability=%s (attempt %d/%d)",
                        rt.backend, type(exc).__name__, cap.name, attempt_idx, len(routes),
                    )
                    continue
                finally:
                    # Guarantees probe flag NEVER leaks even if cancelled while waiting in acquire()!
                    if is_probe and not probe_resolved:
                        sched.breaker.finish_probe_neutral()
                    if slot_acquired and not slot_handed_off:
                        sched.release(priority, executed=slot_executed)

            self._record_event(
                priority=priority,
                workload=workload,
                capability=cap.name,
                error=True,
                total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
            )
            extra_hdrs = {"Retry-After": "1"} if last_err_status == 429 else None
            return JSONResponse(
                {
                    "error": {
                        "message": f"All backends unavailable for capability '{cap.name}': {last_err_msg}",
                        "type": "upstream_error",
                        "code": "all_routes_failed",
                    }
                },
                status_code=last_err_status,
                headers=extra_hdrs,
            )

        except SupersededError:
            self._record_event(
                priority=priority,
                workload=workload,
                capability=cap.name,
                superseded=True,
                total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
            )
            return JSONResponse(
                {
                    "error": {
                        "message": "Request superseded by newer request",
                        "type": "superseded",
                        "code": "superseded",
                    }
                },
                status_code=409,
            )
        except DeadlineExceededError as exc:
            self._record_event(
                priority=priority,
                workload=workload,
                capability=cap.name,
                deadline_expired=True,
                total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
            )
            return JSONResponse(
                {
                    "error": {
                        "message": str(exc),
                        "type": "deadline_exceeded",
                        "code": "deadline_exceeded",
                    }
                },
                status_code=504,
            )
        finally:
            if not handed_off:
                self._unregister_supersede(entry)


def create_app(router: InferenceQoSRouter) -> Starlette:
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def list_models(request: Request) -> JSONResponse:
        lane_param = request.path_params.get("lane")
        lane_obj = router.config.lanes.get(lane_param.strip()) if lane_param else None
        if not router.check_auth(request, lane=lane_obj):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
        status, payload = router.list_models_payload(lane_name=lane_param)
        return JSONResponse(payload, status_code=status)

    async def chat_completions(request: Request) -> Response:
        lane = request.path_params.get("lane")
        return await router.handle_openai_post(request, "/chat/completions", lane_name=lane)

    async def completions(request: Request) -> Response:
        lane = request.path_params.get("lane")
        return await router.handle_openai_post(request, "/completions", lane_name=lane)

    async def embeddings(request: Request) -> Response:
        lane = request.path_params.get("lane")
        return await router.handle_openai_post(request, "/embeddings", lane_name=lane)

    async def capabilities(request: Request) -> JSONResponse:
        if not router.check_auth(request):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
        return JSONResponse(router.capabilities_payload())

    async def admin_metrics(request: Request) -> JSONResponse:
        ok, status = router.check_admin_auth(request)
        if not ok:
            msg = "Admin endpoints disabled (ROUTER_ADMIN_KEY unset)" if status == 503 else "Unauthorized"
            return JSONResponse({"error": {"message": msg, "type": "auth_error"}}, status_code=status)
        return JSONResponse(router.metrics_payload())

    async def admin_reload(request: Request) -> JSONResponse:
        ok, status = router.check_admin_auth(request)
        if not ok:
            msg = "Admin endpoints disabled (ROUTER_ADMIN_KEY unset)" if status == 503 else "Unauthorized"
            return JSONResponse({"error": {"message": msg, "type": "auth_error"}}, status_code=status)
        try:
            async with router._reload_lock:
                # Read & validate config off-thread, then apply scheduler mutations strictly on the event-loop thread!
                new_cfg = await asyncio.to_thread(router.load_config_from_disk)
                res = router.apply_config(new_cfg)
            return JSONResponse(res)
        except Exception as exc:
            log.error("Config reload failed: %s", exc)
            return JSONResponse({"error": "Config reload failed; check server logs"}, status_code=400)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/embeddings", embeddings, methods=["POST"]),
        Route("/v1/capabilities", capabilities, methods=["GET"]),
        Route("/lanes/{lane}/v1/models", list_models, methods=["GET"]),
        Route("/lanes/{lane}/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/lanes/{lane}/v1/completions", completions, methods=["POST"]),
        Route("/lanes/{lane}/v1/embeddings", embeddings, methods=["POST"]),
        Route("/admin/metrics", admin_metrics, methods=["GET"]),
        Route("/admin/reload", admin_reload, methods=["POST"]),
    ]

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        yield
        await router.aclose()

    return Starlette(routes=routes, lifespan=lifespan)


def build_default_app() -> Starlette:
    cfg = RouterConfig.load_file(DEFAULT_CONFIG_PATH)
    api_key = os.environ.get("ROUTER_API_KEY", "").strip()
    admin_key = os.environ.get("ROUTER_ADMIN_KEY", "").strip()
    allow_insecure = os.environ.get("ROUTER_ALLOW_INSECURE_NO_AUTH", "0").strip() == "1"
    if not api_key and not allow_insecure:
        raise RuntimeError(
            "ROUTER_API_KEY must be set (or explicitly set ROUTER_ALLOW_INSECURE_NO_AUTH=1 for local dev)"
        )
    router = InferenceQoSRouter(
        cfg,
        config_path=DEFAULT_CONFIG_PATH,
        api_key=api_key,
        admin_api_key=admin_key,
        allow_unauthenticated=allow_insecure,
    )
    return create_app(router)


def main() -> None:
    app = build_default_app()
    log.info("Starting llm-qos-router on %s:%s", ROUTER_HOST, ROUTER_PORT)
    uvicorn.run(
        app,
        host=ROUTER_HOST,
        port=ROUTER_PORT,
        log_level="warning",
        limit_concurrency=int(os.environ.get("ROUTER_LIMIT_CONCURRENCY", "256")),
        timeout_keep_alive=int(os.environ.get("ROUTER_KEEPALIVE_TIMEOUT", "15")),
    )


if __name__ == "__main__":
    main()
