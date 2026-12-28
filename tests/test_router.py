from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llm_qos_router as qr


def _make_config(
    *,
    max_concurrency: int = 2,
    p0_reserved_slots: int = 1,
    background_max_concurrency: int = 1,
    interactive_hold_ms: float = 100.0,
    max_yield_hold_ms: float = 400.0,
    enable_fallback: bool = False,
    max_queue_depth: int = 64,
) -> qr.RouterConfig:
    raw = {
        "version": 1,
        "header_prefix": "X-QoS",
        "priority_order": [],
        "scheduler": {
            "yield_p2_when_high_active": True,
            "interactive_hold_ms": interactive_hold_ms,
            "max_yield_hold_ms": max_yield_hold_ms,
            "p3_max_concurrent_fraction": 0.5,
            "default_timeout_s": 30.0,
            "max_request_bytes": 65536,
        },
        "lanes": {
            "realtime": {
                "priority": 0,
                "sub_priority": 0,
                "default_capability": "fast-control",
                "allowed_capabilities": ["fast-control"],
                "default_deadline_ms": 1500,
                "max_deadline_ms": 3000,
                "supersede_enabled": True,
            },
            "interactive": {
                "priority": 1,
                "sub_priority": 10,
                "default_capability": "chat-default",
                "allowed_capabilities": ["chat-default"],
                "expose_chat_only": True,
                "supersede_enabled": False,
            },
            "background": {
                "priority": 2,
                "sub_priority": 20,
                "default_capability": "worker-default",
                "allowed_capabilities": ["worker-default"],
                "supersede_enabled": False,
            },
            "batch": {
                "priority": 3,
                "sub_priority": 40,
                "default_capability": "batch-default",
                "allowed_capabilities": ["batch-default"],
                "supersede_enabled": False,
            },
        },
        "backends": {
            "primary": {
                "base_url": "http://primary.local/v1",
                "api_key_env": "TEST_PRIMARY_KEY",
                "local": True,
                "tags": ["local", "high_capacity", "zero_retention"],
                "enabled": True,
                "max_concurrency": max_concurrency,
                "p0_reserved_slots": p0_reserved_slots,
                "background_max_concurrency": background_max_concurrency,
                "max_queue_depth": max_queue_depth,
                "p0_reserved_queue": 4,
                "circuit_failure_threshold": 2,
                "circuit_cooldown_s": 10.0,
                "slo_ttft_ms": 2000,
            },
            "fallback": {
                "base_url": "http://fallback.local/v1",
                "api_key_env": "TEST_FALLBACK_KEY",
                "local": False,
                "tags": ["cloud", "zero_retention"],
                "enabled": enable_fallback,
                "max_concurrency": 4,
                "p0_reserved_slots": 1,
                "background_max_concurrency": 2,
                "circuit_failure_threshold": 2,
                "circuit_cooldown_s": 10.0,
                "slo_ttft_ms": 5000,
            },
        },
        "capabilities": {
            "chat-default": {
                "description": "Interactive chat model",
                "expose_in_chat_models": True,
                "require_tags": ["zero_retention"],
                "default_priority": 1,
                "routes": [
                    {"backend": "primary", "model": "local-chat-v1"},
                    {"backend": "fallback", "model": "cloud-chat-v1"},
                ],
            },
            "fast-control": {
                "description": "Low-latency control capability",
                "expose_in_chat_models": False,
                "require_tags": ["zero_retention"],
                "default_priority": 0,
                "enforced_params": {"temperature": 0},
                "routes": [
                    {"backend": "primary", "model": "local-fast-v1", "timeout_s": 2.0},
                    {"backend": "fallback", "model": "cloud-fast-v1", "timeout_s": 4.0},
                ],
            },
            "worker-default": {
                "description": "Background worker",
                "expose_in_chat_models": False,
                "default_priority": 2,
                "routes": [{"backend": "primary", "model": "local-chat-v1"}],
            },
            "batch-default": {
                "description": "Batch offline",
                "expose_in_chat_models": False,
                "default_priority": 3,
                "routes": [{"backend": "primary", "model": "local-chat-v1"}],
            },
        },
    }
    return qr.RouterConfig.from_dict(raw)


class TestLLMQoSRouter(unittest.IsolatedAsyncioTestCase):
    async def test_fail_closed_auth_and_separate_admin_key(self) -> None:
        cfg = _make_config()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as up:
            # Empty api_key fails closed by default
            router_no_key = qr.InferenceQoSRouter(cfg, api_key="", admin_api_key="", http_client=up)
            app_no_key = qr.create_app(router_no_key)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_no_key), base_url="http://test") as c:
                self.assertEqual((await c.get("/health")).json(), {"status": "ok"})
                self.assertEqual((await c.get("/v1/models")).status_code, 401)
                self.assertEqual((await c.get("/admin/metrics")).status_code, 503)

            # Separate client vs admin key: admin disabled (503) if admin_api_key unset; never falls back to client key
            router_client_only = qr.InferenceQoSRouter(cfg, api_key="client-key", admin_api_key="", http_client=up)
            app_co = qr.create_app(router_client_only)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_co), base_url="http://test") as c:
                self.assertEqual((await c.get("/admin/metrics", headers={"Authorization": "Bearer client-key"})).status_code, 503)

            # Distinct client + admin keys
            router = qr.InferenceQoSRouter(cfg, api_key="client-key", admin_api_key="admin-key", http_client=up)
            app = qr.create_app(router)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
                client_auth = {"Authorization": "Bearer client-key"}
                admin_auth = {"Authorization": "Bearer admin-key"}
                r_chat = await c.get("/lanes/interactive/v1/models", headers=client_auth)
                self.assertEqual(r_chat.status_code, 200)
                self.assertEqual([m["id"] for m in r_chat.json()["data"]], ["chat-default"])
                self.assertEqual((await c.get("/lanes/nonexistent/v1/models", headers=client_auth)).status_code, 404)
                self.assertEqual((await c.get("/admin/metrics", headers=client_auth)).status_code, 401)
                self.assertEqual((await c.get("/admin/metrics", headers=admin_auth)).status_code, 200)

    async def test_p0_reserved_slot_and_strict_priority_ordering(self) -> None:
        cfg = _make_config(
            max_concurrency=2,
            p0_reserved_slots=1,
            background_max_concurrency=1,
            interactive_hold_ms=30.0,
            max_yield_hold_ms=500.0,
        )
        bg_started = asyncio.Event()
        release_bg = asyncio.Event()
        dispatch_order: list[str] = []

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            tag = json.loads(req.content.decode())["messages"][0]["content"]
            dispatch_order.append(tag)
            if tag == "p2-holder":
                bg_started.set()
                await release_bg.wait()
            else:
                await asyncio.sleep(0.02)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": tag}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t_holder = asyncio.create_task(
                    client.post(
                        "/lanes/background/v1/chat/completions",
                        headers=auth,
                        json={"model": "worker-default", "messages": [{"role": "user", "content": "p2-holder"}]},
                    )
                )
                await asyncio.wait_for(bg_started.wait(), timeout=2.0)

                r_p0 = await asyncio.wait_for(
                    client.post(
                        "/lanes/realtime/v1/chat/completions",
                        headers=auth,
                        json={"model": "fast-control", "messages": [{"role": "user", "content": "p0-now"}]},
                    ),
                    timeout=1.0,
                )
                self.assertEqual(r_p0.status_code, 200)
                self.assertEqual(r_p0.headers["X-QoS-Priority"], "P0")
                self.assertFalse(t_holder.done())

                t_p3 = asyncio.create_task(
                    client.post(
                        "/lanes/batch/v1/chat/completions",
                        headers=auth,
                        json={"model": "batch-default", "messages": [{"role": "user", "content": "p3-batch"}]},
                    )
                )
                await asyncio.sleep(0.01)
                t_p2 = asyncio.create_task(
                    client.post(
                        "/lanes/background/v1/chat/completions",
                        headers=auth,
                        json={"model": "worker-default", "messages": [{"role": "user", "content": "p2-queued"}]},
                    )
                )
                await asyncio.sleep(0.01)
                t_p1 = asyncio.create_task(
                    client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "p1-chat"}]},
                    )
                )
                await asyncio.sleep(0.02)

                release_bg.set()
                resps = await asyncio.gather(t_holder, t_p3, t_p2, t_p1)
                for r in resps:
                    self.assertEqual(r.status_code, 200)

                self.assertEqual(dispatch_order, ["p2-holder", "p0-now", "p1-chat", "p2-queued", "p3-batch"])

    async def test_yield_to_interactive_with_antistarvation(self) -> None:
        cfg = _make_config(
            max_concurrency=3,
            p0_reserved_slots=1,
            background_max_concurrency=2,
            interactive_hold_ms=30.0,
            max_yield_hold_ms=140.0,
        )
        p1_running = asyncio.Event()
        release_p1 = asyncio.Event()
        p2_started = asyncio.Event()

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            tag = json.loads(req.content.decode())["messages"][0]["content"]
            if tag == "p1-long":
                p1_running.set()
                await release_p1.wait()
            elif tag == "p2-waiter":
                p2_started.set()
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": tag}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t_p1 = asyncio.create_task(
                    client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "p1-long"}]},
                    )
                )
                await asyncio.wait_for(p1_running.wait(), timeout=2.0)

                t_p2 = asyncio.create_task(
                    client.post(
                        "/lanes/background/v1/chat/completions",
                        headers=auth,
                        json={"model": "worker-default", "messages": [{"role": "user", "content": "p2-waiter"}]},
                    )
                )
                await asyncio.sleep(0.05)
                self.assertFalse(p2_started.is_set())

                await asyncio.wait_for(p2_started.wait(), timeout=1.0)
                r_p2 = await t_p2
                self.assertEqual(r_p2.status_code, 200)
                self.assertGreaterEqual(int(r_p2.headers["X-QoS-Queue-Ms"]), 90)

                release_p1.set()
                self.assertEqual((await t_p1).status_code, 200)

    async def test_supersede_cancels_inflight_request(self) -> None:
        cfg = _make_config(max_concurrency=2, p0_reserved_slots=1, background_max_concurrency=1)
        req1_started = asyncio.Event()
        req1_cancelled = asyncio.Event()

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            tag = json.loads(req.content.decode())["messages"][0]["content"]
            if tag == "frame-1":
                req1_started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    req1_cancelled.set()
                    raise
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": tag}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            hdrs = {"Authorization": "Bearer tok", "X-Supersede-Key": "stream-a"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/lanes/realtime/v1/chat/completions",
                        headers=hdrs,
                        json={"model": "fast-control", "messages": [{"role": "user", "content": "frame-1"}]},
                    )
                )
                await asyncio.wait_for(req1_started.wait(), timeout=2.0)

                r2 = await client.post(
                    "/lanes/realtime/v1/chat/completions",
                    headers=hdrs,
                    json={"model": "fast-control", "messages": [{"role": "user", "content": "frame-2"}]},
                )
                r1 = await t1
                self.assertEqual(r1.status_code, 409)
                self.assertTrue(req1_cancelled.is_set())
                self.assertEqual(r2.status_code, 200)

    async def test_security_hardening_lane_lock_body_strip_enforced_params_and_breaker_isolation(self) -> None:
        cfg = _make_config(enable_fallback=True)
        seen_payloads: list[dict] = []

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode())
            seen_payloads.append(body)
            if body["messages"][0]["content"] == "slow-call":
                raise httpx.ReadTimeout("simulated timeout")
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            admin_auth = {"Authorization": "Bearer adm"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # 1. Unknown lane -> 404 (never falls open)
                self.assertEqual(
                    (await client.post("/lanes/unknown-lane/v1/chat/completions", headers=auth, json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]})).status_code,
                    404,
                )
                # 2. Direct /v1 cannot invoke P0 capability or spoof P0 priority
                self.assertEqual(
                    (await client.post("/v1/chat/completions", headers={**auth, "X-QoS-Workload": "realtime"}, json={"model": "fast-control", "messages": [{"role": "user", "content": "hi"}]})).status_code,
                    403,
                )
                # 3. Caller cannot override enforced_params or inject proxy keys (extra_body/provider/api_base)
                r_enforced = await client.post(
                    "/lanes/realtime/v1/chat/completions",
                    headers=auth,
                    json={
                        "model": "fast-control",
                        "temperature": 1.9,
                        "extra_body": {"provider": {"zdr": False}},
                        "api_base": "http://evil.invalid",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(r_enforced.status_code, 200)
                sent = seen_payloads[-1]
                self.assertEqual(sent["temperature"], 0)
                self.assertNotIn("extra_body", sent)
                self.assertNotIn("api_base", sent)

                # 4. Tiny caller deadline (50ms) MUST NOT poison primary circuit breaker or fail over to cloud!
                for _ in range(3):
                    r_dl = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers={**auth, "X-QoS-Deadline-Ms": "50"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "slow-call"}]},
                    )
                    self.assertEqual(r_dl.status_code, 504)
                m = (await client.get("/admin/metrics", headers=admin_auth)).json()
                self.assertEqual(m["backends"]["primary"]["circuit_breaker"]["state"], "closed")
                self.assertEqual(m["backends"]["primary"]["circuit_breaker"]["consecutive_failures"], 0)

                # 5. Unbounded X-QoS-Workload on /v1 folds into bounded 'default'/'other' (zero cardinality explosion)
                for i in range(10):
                    await client.post(
                        "/v1/chat/completions",
                        headers={**auth, "X-QoS-Workload": f"random-attacker-{i}"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                m2 = (await client.get("/admin/metrics", headers=admin_auth)).json()
                for i in range(10):
                    self.assertNotIn(f"random-attacker-{i}", m2["by_workload"])

                # 6. Oversized body -> 413
                r_big = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    content=b'{"model":"chat-default","messages":[{"role":"user","content":"' + (b"a" * 70000) + b'"}]}',
                )
                self.assertEqual(r_big.status_code, 413)

    async def test_streaming_disconnect_never_leaks_slot_and_inline_key_rejected(self) -> None:
        cfg = _make_config(max_concurrency=2, p0_reserved_slots=1, background_max_concurrency=1)

        class _SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"chunk1"}}]}\n\n'
                await asyncio.sleep(5.0)

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_SlowStream(), headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                async with client.stream(
                    "POST",
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    json={"model": "chat-default", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    async for _chunk in resp.aiter_bytes():
                        break  # Abrupt client disconnect mid-stream!
                await asyncio.sleep(0.05)
                self.assertEqual(router.schedulers["primary"].total_inflight, 0)

        # RouterConfig.load_file() rejects inline plaintext api_key
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            raw = json.loads((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"))
            raw["backends"]["local-primary"]["api_key"] = "inline-secret"
            p.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                qr.RouterConfig.load_file(p)

    async def test_failover_circuit_breaker_and_tag_enforcement(self) -> None:
        raw = json.loads((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"))
        raw["backends"]["local-primary"]["enabled"] = True
        raw["backends"]["cloud-fallback"]["enabled"] = True
        raw["backends"]["untrusted"] = {
            "base_url": "http://untrusted.invalid/v1",
            "api_key_env": "UNTRUSTED_KEY",
            "local": False,
            "tags": ["cloud"],
            "enabled": True,
            "max_concurrency": 4,
            "p0_reserved_slots": 1,
            "background_max_concurrency": 2,
        }
        raw["capabilities"]["chat-default"]["routes"].insert(0, {"backend": "untrusted", "model": "bad"})
        raw["backends"]["local-primary"]["circuit_failure_threshold"] = 2
        cfg = qr.RouterConfig.from_dict(raw)

        seen_hosts: list[str] = []

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            seen_hosts.append(req.url.host)
            if req.url.host == "127.0.0.1":
                return httpx.Response(503, text="overloaded")
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                for _ in range(2):
                    r = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.headers["X-QoS-Backend"], "cloud-fallback")
                self.assertNotIn("untrusted.invalid", seen_hosts)

                seen_hosts.clear()
                r3 = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    json={"model": "chat-default", "messages": [{"role": "user", "content": "hi3"}]},
                )
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(seen_hosts, ["api.example.com"])

    async def test_secondary_audit_regressions_probe_cancel_reload_queue_evict_lane_keys_non_ascii(self) -> None:
        """Regressions for W1-1..W1-6: probe cancel leak, reload thread safety, priority queue eviction, lane keys, non-ASCII bearer."""
        # 1. W1-1: Half-open probe cancelled while queued MUST clear half_open_probe_inflight
        cfg1 = _make_config(max_concurrency=1, p0_reserved_slots=0, background_max_concurrency=1)
        holder_started = asyncio.Event()
        release_holder = asyncio.Event()

        async def mock_hold(req: httpx.Request) -> httpx.Response:
            tag = json.loads(req.content.decode())["messages"][0]["content"]
            if tag == "hold":
                holder_started.set()
                await release_holder.wait()
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": tag}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_hold)) as up:
            router = qr.InferenceQoSRouter(cfg1, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t_hold = asyncio.create_task(
                    client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hold"}]},
                    )
                )
                await asyncio.wait_for(holder_started.wait(), timeout=2.0)

                # Force breaker into half_open state while slot is occupied, enqueue probe, then cancel probe!
                sched = router.schedulers["primary"]
                sched.breaker.consecutive_failures = 2
                sched.breaker.open_until_mono = 1.0  # in the past -> half_open
                t_probe = asyncio.create_task(
                    client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "probe"}]},
                    )
                )
                await asyncio.sleep(0.05)
                self.assertTrue(sched.breaker.half_open_probe_inflight)
                t_probe.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await t_probe
                await asyncio.sleep(0.02)
                self.assertFalse(sched.breaker.half_open_probe_inflight)

                release_holder.set()
                self.assertEqual((await t_hold).status_code, 200)
                # Next request succeeds instead of 503 bricking!
                r_after = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    json={"model": "chat-default", "messages": [{"role": "user", "content": "after"}]},
                )
                self.assertEqual(r_after.status_code, 200)

        # 2. W1-3: Higher-priority P1 evicts queued P3 when max_queue_depth=1
        cfg2 = _make_config(max_concurrency=1, p0_reserved_slots=0, background_max_concurrency=1, max_queue_depth=1)
        h2_started = asyncio.Event()
        h2_release = asyncio.Event()

        async def mock_q(req: httpx.Request) -> httpx.Response:
            tag = json.loads(req.content.decode())["messages"][0]["content"]
            if tag == "hold-p3":
                h2_started.set()
                await h2_release.wait()
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": tag}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_q)) as up:
            router = qr.InferenceQoSRouter(cfg2, api_key="tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t_h = asyncio.create_task(
                    client.post("/lanes/batch/v1/chat/completions", headers=auth, json={"model": "batch-default", "messages": [{"role": "user", "content": "hold-p3"}]})
                )
                await asyncio.wait_for(h2_started.wait(), timeout=2.0)
                t_p3q = asyncio.create_task(
                    client.post("/lanes/batch/v1/chat/completions", headers=auth, json={"model": "batch-default", "messages": [{"role": "user", "content": "queued-p3"}]})
                )
                await asyncio.sleep(0.03)
                t_p1 = asyncio.create_task(
                    client.post("/lanes/interactive/v1/chat/completions", headers=auth, json={"model": "chat-default", "messages": [{"role": "user", "content": "urgent-p1"}]})
                )
                await asyncio.sleep(0.03)
                h2_release.set()
                r_h, r_p3q, r_p1 = await asyncio.gather(t_h, t_p3q, t_p1)
                self.assertEqual(r_h.status_code, 200)
                self.assertEqual(r_p3q.status_code, 429)  # Evicted by P1!
                self.assertEqual(r_p1.status_code, 200)   # P1 admitted and succeeded!

        # 3. W1-4, W1-5, W1-6: Keyed lane fails closed when env unset, cannot be bypassed via /v1, non-ASCII bearer returns 401
        raw3 = json.loads((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"))
        raw3["lanes"]["interactive"]["api_key_env"] = "TEST_LANE_SECRET_XYZ"
        cfg3 = qr.RouterConfig.from_dict(raw3)
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}))) as up:
            router = qr.InferenceQoSRouter(cfg3, api_key="global-tok", admin_api_key="adm", http_client=up)
            app = qr.create_app(router)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # Unset lane env fails closed (401) even with valid global key
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("TEST_LANE_SECRET_XYZ", None)
                    r_unset = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers={"Authorization": "Bearer global-tok"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_unset.status_code, 401)

                # Set lane env -> global key rejected on path AND cannot select keyed lane via /v1 workload header
                with patch.dict(os.environ, {"TEST_LANE_SECRET_XYZ": "lane-only-secret"}, clear=False):
                    r_path_bad = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers={"Authorization": "Bearer global-tok"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_path_bad.status_code, 401)
                    r_path_ok = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers={"Authorization": "Bearer lane-only-secret"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_path_ok.status_code, 200)
                    r_v1 = await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer global-tok", "X-QoS-Workload": "interactive"},
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_v1.status_code, 200)
                    self.assertEqual(r_v1.headers["X-QoS-Workload"], "default")  # Did NOT adopt keyed lane!

                # W1-6: Non-ASCII bearer token (decoded from raw latin-1 ASGI header) returns False cleanly (never TypeError 500)
                from starlette.requests import Request as _StarletteRequest
                fake_req = _StarletteRequest({"type": "http", "headers": [(b"authorization", b"Bearer caf\xe9")]})
                self.assertFalse(router._check_bearer(fake_req, "global-tok"))

        # 4. W1-2: /admin/reload applies scheduler mutations on event-loop thread
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "router.json"
            p.write_text((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"), encoding="utf-8")
            cfg4 = qr.RouterConfig.load_file(p)
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as up:
                router = qr.InferenceQoSRouter(cfg4, config_path=p, api_key="tok", admin_api_key="adm", http_client=up)
                called_on_loop = []
                orig_apply = router.apply_config
                loop_ref = asyncio.get_running_loop()

                def tracked_apply(new_cfg):
                    called_on_loop.append(asyncio.get_running_loop() is loop_ref)
                    return orig_apply(new_cfg)

                router.apply_config = tracked_apply  # type: ignore[method-assign]
                app = qr.create_app(router)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    r_rel = await client.post("/admin/reload", headers={"Authorization": "Bearer adm"})
                    self.assertEqual(r_rel.status_code, 200)
                    self.assertEqual(called_on_loop, [True])


if __name__ == "__main__":
    unittest.main()
