#!/usr/bin/env python3
"""
llm-qos-router: Engine-agnostic OpenAI-compatible QoS & Capability Router.

Sits in front of one or more OpenAI-compatible inference servers (vLLM, llama.cpp,
MLX/vllm-mlx, exo, Ollama, SGLang, LiteLLM, or remote APIs) and provides:
  - 4-tier priority scheduling (P0 Realtime > P1 Interactive > P2 Background > P3 Batch)
  - Reserved P0 emergency slots + yield-to-interactive throttling with anti-starvation aging
  - Authoritative path-scoped lanes (/lanes/{lane}/v1/...) with priority floors & capability allowlists
  - Latest-wins superseding (X-Supersede-Key) that cancels both queued AND in-flight stale requests
  - End-to-end deadline enforcement (<prefix>-Deadline-Ms)
  - Tag-gated capability routing (backend tags + capability require_tags) with failover & circuit breakers
  - Streaming SSE pass-through with upstream abort on client disconnect or supersede
  - Live per-priority / per-workload / per-capability / per-backend metrics (/admin/metrics)
  - Zero-downtime hot config reload (POST /admin/reload)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import hmac
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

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
ROUTER_HOST = os.environ.get("ROUTER_HOST", "0.0.0.0")
ROUTER_PORT = int(os.environ.get("ROUTER_PORT", "4000"))

PRIORITY_LABELS = {0: "P0", 1: "P1", 2: "P2", 3: "P3"}


def parse_priority(raw: str | int | None, default: int = 1) -> int:
    if raw is None:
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
        val = usage.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        val = details.get("cached_tokens")
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return 0


class SupersededError(Exception):
    """Raised when a newer request with the same X-Supersede-Key supersedes this request."""


class DeadlineExceededError(Exception):
    """Raised when a request's deadline expires before dispatch or completion."""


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


@dataclasses.dataclass
class LaneConfig:
    name: str
    priority: int = 1
    sub_priority: int = 10
    default_capability: str = ""
    allowed_capabilities: list[str] = dataclasses.field(default_factory=list)
    default_deadline_ms: int | None = None
    supersede_enabled: bool = False
    expose_chat_only: bool = False


@dataclasses.dataclass
class SchedulerConfig:
    yield_p2_when_high_active: bool = True
    interactive_hold_ms: float = 250.0
    max_yield_hold_ms: float = 15000.0
    p3_max_concurrent_fraction: float = 0.5
    default_timeout_s: float = 300.0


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
    def from_dict(cls, raw: dict[str, Any]) -> "RouterConfig":
        if not isinstance(raw, dict):
            raise ValueError("Router config root must be a JSON object")
        header_prefix = str(raw.get("header_prefix") or "X-QoS").strip().rstrip("-") or "X-QoS"
        sc_raw = raw.get("scheduler") or {}
        scheduler = SchedulerConfig(
            yield_p2_when_high_active=bool(sc_raw.get("yield_p2_when_high_active", True)),
            interactive_hold_ms=max(0.0, float(sc_raw.get("interactive_hold_ms", 250.0))),
            max_yield_hold_ms=max(100.0, float(sc_raw.get("max_yield_hold_ms", 15000.0))),
            p3_max_concurrent_fraction=max(0.1, min(1.0, float(sc_raw.get("p3_max_concurrent_fraction", 0.5)))),
            default_timeout_s=max(1.0, float(sc_raw.get("default_timeout_s", 300.0))),
        )
        lanes: dict[str, LaneConfig] = {}
        for lname, lraw in (raw.get("lanes") or {}).items():
            if not isinstance(lraw, dict):
                continue
            lanes[lname] = LaneConfig(
                name=lname,
                priority=parse_priority(lraw.get("priority", 1), default=1),
                sub_priority=int(lraw.get("sub_priority", 10)),
                default_capability=str(lraw.get("default_capability") or "").strip(),
                allowed_capabilities=[
                    str(c).strip() for c in (lraw.get("allowed_capabilities") or []) if str(c).strip()
                ],
                default_deadline_ms=(
                    int(lraw["default_deadline_ms"])
                    if lraw.get("default_deadline_ms") is not None
                    else None
                ),
                supersede_enabled=bool(lraw.get("supersede_enabled", False)),
                expose_chat_only=bool(lraw.get("expose_chat_only", False)),
            )

        backends: dict[str, BackendConfig] = {}
        for bname, braw in (raw.get("backends") or {}).items():
            if not isinstance(braw, dict):
                continue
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
                base_url=str(braw.get("base_url") or "").rstrip("/"),
                api_key_env=str(braw.get("api_key_env") or "").strip(),
                api_key_static=str(braw.get("api_key") or "").strip(),
                local=bool(braw.get("local", False)),
                tags=tags,
                enabled=bool(braw.get("enabled", True)),
                max_concurrency=max_c,
                p0_reserved_slots=p0_res,
                background_max_concurrency=bg_max,
                circuit_failure_threshold=max(1, int(braw.get("circuit_failure_threshold", 3))),
                circuit_cooldown_s=max(1.0, float(braw.get("circuit_cooldown_s", 20.0))),
                slo_ttft_ms=max(0.0, float(braw.get("slo_ttft_ms", 5000.0))),
                notes=str(braw.get("notes") or ""),
            )

        capabilities: dict[str, CapabilityConfig] = {}
        for cname, craw in (raw.get("capabilities") or {}).items():
            if not isinstance(craw, dict):
                continue
            routes: list[RouteTarget] = []
            for r in craw.get("routes") or []:
                if not isinstance(r, dict):
                    continue
                b = str(r.get("backend") or "").strip()
                m = str(r.get("model") or "").strip()
                if not b or not m:
                    continue
                t_s = float(r["timeout_s"]) if r.get("timeout_s") is not None else None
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
        return cls.from_dict(raw)


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 20.0):
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_s = max(1.0, cooldown_s)
        self.consecutive_failures = 0
        self.open_until_mono = 0.0
        self.last_error = ""
        self.total_trips = 0
        self.slo_breaches = 0

    def is_open(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self.open_until_mono

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.open_until_mono = 0.0
        self.last_error = ""

    def record_failure(self, err: str) -> bool:
        self.consecutive_failures += 1
        self.last_error = str(err)[:120]
        if self.consecutive_failures >= self.failure_threshold:
            self.open_until_mono = time.monotonic() + self.cooldown_s
            self.total_trips += 1
            return True
        return False

    def record_slo_breach(self) -> None:
        self.slo_breaches += 1

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        open_now = now < self.open_until_mono
        return {
            "state": "open" if open_now else "closed",
            "consecutive_failures": self.consecutive_failures,
            "open_remaining_s": round(max(0.0, self.open_until_mono - now), 2) if open_now else 0.0,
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
        self.backend = backend
        self.sched_cfg = sched_cfg
        self.breaker.failure_threshold = backend.circuit_failure_threshold
        self.breaker.cooldown_s = backend.circuit_cooldown_s
        self._dispatch_ready()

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
        )
        if not has_ahead:
            ok, wake_in = self._can_admit(probe, t0, has_p0_waiting=has_p0, has_high_waiting=has_high)
            if ok:
                self._inflight[entry.priority] += 1
                return 0.0
            if wake_in is not None:
                self._schedule_wake(wake_in)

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
                        self.release(entry.priority)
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
                        self.release(entry.priority)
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

    def release(self, priority: int) -> None:
        self._inflight[priority] = max(0, self._inflight[priority] - 1)
        if priority <= 1:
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
            "base_url": self.backend.base_url,
            "max_concurrency": self.backend.max_concurrency,
            "p0_reserved_slots": self.backend.p0_reserved_slots,
            "background_max_concurrency": self.backend.background_max_concurrency,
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


class InferenceQoSRouter:
    """Stateful engine managing backends, capability routing, superseding, and telemetry."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        config_path: Path | None = None,
        api_key: str = "",
        admin_api_key: str = "",
        http_client: httpx.AsyncClient | None = None,
    ):
        self.config = config
        self.config_path = config_path
        self.api_key = api_key
        self.admin_api_key = admin_api_key or api_key
        self.started_at = time.time()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        )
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
        if self.config.header_prefix.lower() != "x-qos":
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
                del self.schedulers[stale]

    def reload_from_disk(self) -> dict[str, Any]:
        if not self.config_path or not self.config_path.is_file():
            raise RuntimeError("Router config_path is not configured or missing")
        new_cfg = RouterConfig.load_file(self.config_path)
        self.config = new_cfg
        self._sync_schedulers()
        log.info(
            "Reloaded router config from %s (backends=%d, capabilities=%d)",
            self.config_path,
            len(self.config.backends),
            len(self.config.capabilities),
        )
        return {
            "status": "reloaded",
            "backends": list(self.config.backends.keys()),
            "enabled_backends": [k for k, b in self.config.backends.items() if b.enabled],
            "capabilities": list(self.config.capabilities.keys()),
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _bucket(self, store: dict[str, MetricsBucket], key: str) -> MetricsBucket:
        b = store.get(key)
        if b is None:
            b = MetricsBucket()
            store[key] = b
        return b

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
        failover: bool = False,
        queue_ms: float | None = None,
        ttft_ms: float | None = None,
        total_ms: float | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        targets = [
            self._bucket(self.metrics_by_priority, PRIORITY_LABELS[priority]),
            self._bucket(self.metrics_by_workload, workload),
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
            if failover:
                m.failovers += 1
            if queue_ms is not None:
                m.queue_ms.append(queue_ms)
            if ttft_ms is not None:
                m.ttft_ms.append(ttft_ms)
            if total_ms is not None:
                m.total_ms.append(total_ms)
            if isinstance(usage, dict):
                m.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                m.completion_tokens += int(usage.get("completion_tokens") or 0)
                m.cached_tokens += _extract_cached_tokens(usage)

    def _check_bearer(self, request: Request, expected: str) -> bool:
        if not expected:
            return True
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        return bool(token) and hmac.compare_digest(token, expected)

    def check_auth(self, request: Request) -> bool:
        return self._check_bearer(request, self.api_key)

    def check_admin_auth(self, request: Request) -> bool:
        return self._check_bearer(request, self.admin_api_key)

    def resolve_lane_and_capability(
        self,
        *,
        lane_name: str | None,
        headers: Any,
        requested_model: str,
    ) -> tuple[LaneConfig | None, str, int, int, CapabilityConfig | None, str | None]:
        path_lane = (lane_name or "").strip()
        hdr_workload = self._get_prefixed_header(headers, "Workload")
        raw_workload = path_lane or hdr_workload
        lane = self.config.lanes.get(raw_workload) if raw_workload else None

        cap_override = self._get_prefixed_header(headers, "Capability")
        cap_name = cap_override or requested_model.strip() or (lane.default_capability if lane else "")
        cap = self.config.capabilities.get(cap_name)

        if lane and lane.allowed_capabilities and cap_name not in lane.allowed_capabilities:
            return (
                lane,
                raw_workload,
                lane.priority,
                lane.sub_priority,
                None,
                f"Capability '{cap_name}' is not permitted on lane '{lane.name}'",
            )

        workload = raw_workload or (cap_name if cap_name in self.config.lanes else "default")
        default_prio = lane.priority if lane else (cap.default_priority if cap else 1)
        default_sub = lane.sub_priority if lane else (default_prio * 10 + 5)

        prio_hdr = self._get_prefixed_header(headers, "Priority")
        requested_prio = parse_priority(prio_hdr or None, default=default_prio)
        prio_floor = lane.priority if lane else (cap.default_priority if cap else 1)
        priority = max(prio_floor, requested_prio)
        sub_priority = default_sub if priority == default_prio else (priority * 10)
        return lane, workload, priority, sub_priority, cap, None

    def _route_eligible(self, cap: CapabilityConfig, backend: BackendConfig) -> bool:
        if not backend.enabled:
            return False
        if cap.require_tags and not cap.require_tags.issubset(backend.tags):
            return False
        return True

    def select_routes(self, cap: CapabilityConfig) -> list[tuple[RouteTarget, BackendScheduler]]:
        healthy: list[tuple[RouteTarget, BackendScheduler]] = []
        opened: list[tuple[RouteTarget, BackendScheduler]] = []
        now = time.monotonic()
        for rt in cap.routes:
            sched = self.schedulers.get(rt.backend)
            if not sched or not self._route_eligible(cap, sched.backend):
                continue
            if sched.breaker.is_open(now):
                opened.append((rt, sched))
            else:
                healthy.append((rt, sched))
        if healthy:
            return healthy + opened
        opened.sort(key=lambda pair: pair[1].breaker.open_until_mono)
        return opened

    def list_models_payload(self, lane_name: str | None = None) -> dict[str, Any]:
        lane = self.config.lanes.get(lane_name) if lane_name else None
        chat_only = bool(lane and lane.expose_chat_only)
        items = []
        now_i = int(time.time())
        for cname, cap in self.config.capabilities.items():
            if chat_only and not cap.expose_in_chat_models:
                continue
            if lane and lane.allowed_capabilities and cname not in lane.allowed_capabilities:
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
        return {"object": "list", "data": items}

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
            "active_supersede_keys": sorted(f"{w}:{k}" for w, k in self._active_supersede.keys()),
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
            log.info("Superseding stale request on key=%s (workload=%s)", key, prev.workload)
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

    async def handle_openai_post(
        self,
        request: Request,
        endpoint_suffix: str,
        lane_name: str | None = None,
    ) -> Response:
        if not self.check_auth(request):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}}, status_code=400)

        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}}, status_code=400)

        req_model = str(body.get("model") or "").strip()
        lane, workload, priority, sub_priority, cap, policy_err = self.resolve_lane_and_capability(
            lane_name=lane_name,
            headers=request.headers,
            requested_model=req_model,
        )
        if policy_err is not None:
            return JSONResponse(
                {
                    "error": {
                        "message": policy_err,
                        "type": "permission_error",
                        "code": "capability_not_allowed_on_lane",
                    }
                },
                status_code=403,
            )
        if cap is None:
            return JSONResponse(
                {
                    "error": {
                        "message": f"Unknown model/capability '{req_model}'. Check /v1/capabilities.",
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                    }
                },
                status_code=404,
            )

        routes = self.select_routes(cap)
        if not routes:
            return JSONResponse(
                {
                    "error": {
                        "message": f"No eligible enabled backend available for capability '{cap.name}'",
                        "type": "service_unavailable",
                        "code": "no_backend",
                    }
                },
                status_code=503,
            )

        raw_dl = self._get_prefixed_header(request.headers, "Deadline-Ms")
        deadline_ms: int | None = None
        if raw_dl:
            try:
                deadline_ms = max(50, int(raw_dl))
            except ValueError:
                deadline_ms = None
        elif lane and lane.default_deadline_ms:
            deadline_ms = lane.default_deadline_ms
        deadline_mono = (time.monotonic() + (deadline_ms / 1000.0)) if deadline_ms else None

        raw_supersede = (request.headers.get("x-supersede-key") or "").strip()
        supersede_key = raw_supersede if (lane is not None and lane.supersede_enabled) else ""
        prefix_key = self._get_prefixed_header(request.headers, "Prefix-Key")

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

        base_payload = dict(body)
        for pk, pv in cap.default_params.items():
            base_payload.setdefault(pk, pv)

        is_stream = bool(base_payload.get("stream", False)) and endpoint_suffix == "/chat/completions"
        req_start_mono = time.monotonic()
        handed_off = False

        last_err_status = 502
        last_err_msg = "All routes failed"
        attempt_idx = 0

        try:
            for rt, sched in routes:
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

                queue_ms = await sched.acquire(entry)
                slot_handed_off = False
                try:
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
                    if prefix_key:
                        up_headers[self._hdr_name("Prefix-Key")] = prefix_key
                    up_headers[self._hdr_name("Priority")] = PRIORITY_LABELS[priority]
                    up_headers[self._hdr_name("Workload")] = workload

                    route_timeout = rt.timeout_s if rt.timeout_s is not None else self.config.scheduler.default_timeout_s
                    eff_timeout = min(route_timeout, max(0.05, rem_s)) if rem_s is not None else route_timeout

                    if not is_stream:
                        up_t0 = time.monotonic()
                        call_task = asyncio.create_task(
                            self._client.post(up_url, json=up_payload, headers=up_headers, timeout=eff_timeout)
                        )
                        entry.inflight_task = call_task
                        try:
                            r = await call_task
                        except asyncio.CancelledError:
                            if entry.superseded:
                                raise SupersededError("Superseded while awaiting upstream")
                            raise
                        finally:
                            if entry.inflight_task is call_task:
                                entry.inflight_task = None

                        ttft_ms = round((time.monotonic() - up_t0) * 1000.0, 2)
                        total_ms = round((time.monotonic() - req_start_mono) * 1000.0, 2)

                        if r.status_code >= 500:
                            sched.breaker.record_failure(f"HTTP {r.status_code}")
                            last_err_status = r.status_code
                            last_err_msg = f"HTTP {r.status_code}"
                            log.warning(
                                "Upstream %s returned HTTP %s for capability=%s (attempt %d/%d)",
                                rt.backend, r.status_code, cap.name, attempt_idx, len(routes),
                            )
                            continue

                        sched.breaker.record_success()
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
                        return PlainTextResponse(status_code=r.status_code, content=r.text, headers=resp_headers)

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
                        if entry.superseded:
                            raise SupersededError("Superseded while connecting upstream")
                        raise
                    finally:
                        if entry.inflight_task is send_task:
                            entry.inflight_task = None

                    if r.status_code >= 500:
                        await r.aread()
                        await r.aclose()
                        sched.breaker.record_failure(f"HTTP {r.status_code}")
                        last_err_status = r.status_code
                        last_err_msg = f"HTTP {r.status_code}"
                        continue

                    if r.status_code >= 400:
                        raw_err = await r.aread()
                        await r.aclose()
                        sched.breaker.record_success()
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
                            content=raw_err.decode("utf-8", errors="replace"),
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
                    slot_handed_off = True
                    handed_off = True

                    async def _stream_body():
                        first_chunk_ms: float | None = None
                        usage_seen: dict[str, Any] | None = None
                        buf = ""
                        completed_ok = False
                        superseded_mid = False
                        deadline_mid = False
                        aiter = r.aiter_bytes()
                        try:
                            while True:
                                if entry.superseded:
                                    superseded_mid = True
                                    break
                                if await request.is_disconnected():
                                    break
                                rem_now = entry.remaining_s()
                                if rem_now is not None and rem_now <= 0.0:
                                    deadline_mid = True
                                    break

                                next_chunk_task = asyncio.create_task(aiter.__anext__())
                                cancel_wait_task = asyncio.create_task(entry.cancel_event.wait())
                                try:
                                    done, pending = await asyncio.wait(
                                        {next_chunk_task, cancel_wait_task},
                                        timeout=rem_now if rem_now is not None else None,
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                    for p in pending:
                                        p.cancel()
                                    if not done:
                                        deadline_mid = True
                                        break
                                    if cancel_wait_task in done and entry.superseded:
                                        superseded_mid = True
                                        break
                                    if next_chunk_task in done:
                                        try:
                                            chunk = next_chunk_task.result()
                                        except StopAsyncIteration:
                                            completed_ok = True
                                            break
                                    else:
                                        continue
                                finally:
                                    for t in (next_chunk_task, cancel_wait_task):
                                        if not t.done():
                                            t.cancel()

                                if first_chunk_ms is None and chunk:
                                    first_chunk_ms = round((time.monotonic() - up_t0) * 1000.0, 2)
                                    if (
                                        sched.backend.slo_ttft_ms > 0
                                        and first_chunk_ms > sched.backend.slo_ttft_ms
                                        and priority <= 1
                                    ):
                                        sched.breaker.record_slo_breach()

                                yield chunk
                                buf += chunk.decode("utf-8", errors="ignore")
                                while "\n" in buf:
                                    line, buf = buf.split("\n", 1)
                                    line = line.strip()
                                    if line.startswith("data: ") and line != "data: [DONE]":
                                        try:
                                            obj = json.loads(line[6:])
                                            if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
                                                usage_seen = obj["usage"]
                                        except Exception:
                                            pass
                        except (asyncio.CancelledError, httpx.HTTPError):
                            pass
                        finally:
                            await r.aclose()
                            sched.release(priority)
                            self._unregister_supersede(entry)
                            self._record_event(
                                priority=priority,
                                workload=workload,
                                capability=cap.name,
                                backend=rt.backend,
                                completed=completed_ok,
                                superseded=superseded_mid,
                                deadline_expired=deadline_mid,
                                error=(not completed_ok and not superseded_mid and not deadline_mid),
                                queue_ms=queue_ms,
                                ttft_ms=first_chunk_ms,
                                total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
                                usage=usage_seen,
                            )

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
                    return StreamingResponse(
                        _stream_body(),
                        status_code=r.status_code,
                        media_type="text/event-stream",
                        headers=stream_hdrs,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    sched.breaker.record_failure(type(exc).__name__)
                    last_err_status = 504 if isinstance(exc, httpx.TimeoutException) else 502
                    last_err_msg = type(exc).__name__
                    log.warning(
                        "Upstream %s transport/timeout error (%s) for capability=%s (attempt %d/%d)",
                        rt.backend, type(exc).__name__, cap.name, attempt_idx, len(routes),
                    )
                    continue
                finally:
                    if not slot_handed_off:
                        sched.release(priority)

            self._record_event(
                priority=priority,
                workload=workload,
                capability=cap.name,
                error=True,
                total_ms=round((time.monotonic() - req_start_mono) * 1000.0, 2),
            )
            return JSONResponse(
                {
                    "error": {
                        "message": f"All backends failed for capability '{cap.name}': {last_err_msg}",
                        "type": "upstream_error",
                        "code": "all_routes_failed",
                    }
                },
                status_code=last_err_status,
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
                        "message": f"Request superseded by newer request on key '{supersede_key}'",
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
        enabled = [k for k, b in router.config.backends.items() if b.enabled]
        return JSONResponse({
            "status": "ok",
            "service": "llm-qos-router",
            "enabled_backends": enabled,
            "capabilities_count": len(router.config.capabilities),
            "uptime_s": round(time.time() - router.started_at, 1),
        })

    async def list_models(request: Request) -> JSONResponse:
        if not router.check_auth(request):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
        lane = request.path_params.get("lane")
        return JSONResponse(router.list_models_payload(lane_name=lane))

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
        if not router.check_admin_auth(request):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
        return JSONResponse(router.metrics_payload())

    async def admin_reload(request: Request) -> JSONResponse:
        if not router.check_admin_auth(request):
            return JSONResponse({"error": {"message": "Unauthorized", "type": "auth_error"}}, status_code=401)
        try:
            res = router.reload_from_disk()
            return JSONResponse(res)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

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
    router = InferenceQoSRouter(cfg, config_path=DEFAULT_CONFIG_PATH, api_key=api_key, admin_api_key=admin_key)
    return create_app(router)


def main() -> None:
    app = build_default_app()
    log.info("Starting llm-qos-router on %s:%s (config=%s)", ROUTER_HOST, ROUTER_PORT, DEFAULT_CONFIG_PATH)
    uvicorn.run(app, host=ROUTER_HOST, port=ROUTER_PORT, log_level="warning")


if __name__ == "__main__":
    main()
