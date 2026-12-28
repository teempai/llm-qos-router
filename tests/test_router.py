from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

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
        },
        "lanes": {
            "realtime": {
                "priority": 0,
                "sub_priority": 0,
                "default_capability": "fast-control",
                "allowed_capabilities": ["fast-control"],
                "default_deadline_ms": 1500,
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
                "supersede_enabled": False,
            },
            "batch": {
                "priority": 3,
                "sub_priority": 40,
                "default_capability": "batch-default",
                "supersede_enabled": False,
            },
        },
        "backends": {
            "primary": {
                "base_url": "http://primary.local/v1",
                "api_key": "primary-key",
                "local": True,
                "tags": ["local", "high_capacity", "zero_retention"],
                "enabled": True,
                "max_concurrency": max_concurrency,
                "p0_reserved_slots": p0_reserved_slots,
                "background_max_concurrency": background_max_concurrency,
                "circuit_failure_threshold": 2,
                "circuit_cooldown_s": 10.0,
                "slo_ttft_ms": 2000,
            },
            "fallback": {
                "base_url": "http://fallback.local/v1",
                "api_key": "fallback-key",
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
                "default_params": {"temperature": 0},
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
    async def test_models_filtering_and_separate_admin_auth(self) -> None:
        cfg = _make_config()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="client-key", admin_api_key="admin-key", http_client=up)
            app = qr.create_app(router)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                self.assertEqual((await client.get("/health")).status_code, 200)
                self.assertEqual((await client.get("/v1/models")).status_code, 401)

                client_auth = {"Authorization": "Bearer client-key"}
                admin_auth = {"Authorization": "Bearer admin-key"}

                # Interactive lane only exposes chat models
                r_chat = await client.get("/lanes/interactive/v1/models", headers=client_auth)
                self.assertEqual(r_chat.status_code, 200)
                self.assertEqual([m["id"] for m in r_chat.json()["data"]], ["chat-default"])

                # /v1/models exposes all eligible capabilities
                r_all = await client.get("/v1/models", headers=client_auth)
                self.assertEqual(r_all.status_code, 200)
                self.assertIn("fast-control", {m["id"] for m in r_all.json()["data"]})

                # Admin endpoint rejects client key when ROUTER_ADMIN_KEY is distinct
                self.assertEqual((await client.get("/admin/metrics", headers=client_auth)).status_code, 401)
                self.assertEqual((await client.get("/admin/metrics", headers=admin_auth)).status_code, 200)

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
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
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

                # P0 executes immediately via reserved slot while P2 holds the non-P0 slot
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
                self.assertEqual(r_p0.headers["X-QoS-Local"], "1")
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
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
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

    async def test_supersede_cancels_inflight_request_on_enabled_lane_only(self) -> None:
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
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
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
                self.assertEqual(r1.json()["error"]["code"], "superseded")
                self.assertTrue(req1_cancelled.is_set())
                self.assertEqual(r2.status_code, 200)

    async def test_deadline_expires_in_queue(self) -> None:
        cfg = _make_config(max_concurrency=1, p0_reserved_slots=0, background_max_concurrency=1)
        started = asyncio.Event()
        release = asyncio.Event()

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            started.set()
            await release.wait()
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "messages": [{"role": "user", "content": "hold"}]},
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=2.0)

                r_exp = await client.post(
                    "/lanes/realtime/v1/chat/completions",
                    headers={**auth, "X-QoS-Deadline-Ms": "75"},
                    json={"model": "fast-control", "messages": [{"role": "user", "content": "tight"}]},
                )
                self.assertEqual(r_exp.status_code, 504)
                self.assertEqual(r_exp.json()["error"]["code"], "deadline_exceeded")

                release.set()
                self.assertEqual((await t1).status_code, 200)

    async def test_failover_circuit_breaker_and_tag_enforcement(self) -> None:
        raw = json.loads((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"))
        raw["backends"]["local-primary"]["enabled"] = True
        raw["backends"]["cloud-fallback"]["enabled"] = True
        # Add an untagged backend and verify require_tags=['zero_retention'] skips it
        raw["backends"]["untrusted"] = {
            "base_url": "http://untrusted.invalid/v1",
            "api_key": "x",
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
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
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

                # Third call skips tripped primary circuit
                seen_hosts.clear()
                r3 = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    json={"model": "chat-default", "messages": [{"role": "user", "content": "hi3"}]},
                )
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(seen_hosts, ["api.example.com"])

    async def test_lane_isolation_blocks_capability_crossover_and_priority_escalation(self) -> None:
        cfg = _make_config()

        async def mock_upstream(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
            router = qr.InferenceQoSRouter(cfg, api_key="tok", http_client=up)
            app = qr.create_app(router)
            auth = {"Authorization": "Bearer tok"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                r_forbid = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers=auth,
                    json={"model": "fast-control", "messages": [{"role": "user", "content": "probe"}]},
                )
                self.assertEqual(r_forbid.status_code, 403)

                r_esc = await client.post(
                    "/lanes/interactive/v1/chat/completions",
                    headers={**auth, "X-QoS-Priority": "P0", "X-QoS-Workload": "realtime"},
                    json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_esc.status_code, 200)
                self.assertEqual(r_esc.headers["X-QoS-Priority"], "P1")
                self.assertEqual(r_esc.headers["X-QoS-Workload"], "interactive")

    async def test_streaming_sse_metrics_and_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "router.json"
            raw = json.loads((REPO_ROOT / "router.example.json").read_text(encoding="utf-8"))
            cfg_path.write_text(json.dumps(raw), encoding="utf-8")
            cfg = qr.RouterConfig.load_file(cfg_path)

            async def mock_upstream(req: httpx.Request) -> httpx.Response:
                sse = (
                    b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n'
                    b'data: {"id":"1","choices":[{"delta":{"content":"!"}}],"usage":{"prompt_tokens":100,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":75}}}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream)) as up:
                router = qr.InferenceQoSRouter(cfg, config_path=cfg_path, api_key="tok", http_client=up)
                app = qr.create_app(router)
                auth = {"Authorization": "Bearer tok"}
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    r = await client.post(
                        "/lanes/interactive/v1/chat/completions",
                        headers=auth,
                        json={"model": "chat-default", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertIn("[DONE]", r.text)

                    m = (await client.get("/admin/metrics", headers=auth)).json()
                    self.assertEqual(m["by_workload"]["interactive"]["cache_hit_pct"], 75.0)

                    raw["backends"]["local-fast"]["enabled"] = True
                    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
                    rel = await client.post("/admin/reload", headers=auth)
                    self.assertEqual(rel.status_code, 200)
                    self.assertIn("local-fast", rel.json()["enabled_backends"])


if __name__ == "__main__":
    unittest.main()
