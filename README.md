# llm-qos-router

An **engine-agnostic, OpenAI-compatible QoS, priority preemption, and capability router** for local and hybrid LLM deployments.

When multiple workloads share finite inference hardware—such as interactive chat, latency-critical control loops, background agent workers, and batch indexing—a naive FIFO proxy lets heavy background prefills starve interactive users and time-critical requests. `llm-qos-router` sits in front of any OpenAI-compatible backend (**vLLM, llama.cpp, MLX / vllm-mlx, exo, Ollama, SGLang, LiteLLM, or cloud APIs**) and enforces workload isolation, priority scheduling, failover, and observability declaratively via JSON.

## Features

- **4-Tier Priority Scheduling (`P0` → `P3`) + Sub-Priorities**
  - `P0` (**Realtime / Critical**): Reserved emergency concurrency slots (`p0_reserved_slots`) bypass saturated background pools immediately.
  - `P1` (**Interactive**): Jumps ahead of queued `P2`/`P3` work and triggers **yield-to-interactive** throttling.
  - `P2` (**Background**): Capped by `background_max_concurrency`, yields while `P0`/`P1` traffic is active, and protected by **anti-starvation aging** (`max_yield_hold_ms`).
  - `P3` (**Batch**): Strictly opportunistic offline work.
- **Authoritative Path-Scoped Lanes (`/lanes/{lane}/v1/...`)**
  - Clients that cannot set custom HTTP headers simply point their OpenAI base URL to `/lanes/interactive/v1` or `/lanes/background/v1`.
  - Lanes enforce **priority floors** (headers can only demote, never escalate above the lane's priority) and optional **`allowed_capabilities`** allowlists.
  - Chat lanes with `expose_chat_only: true` keep `/models` clean for end-user UIs while internal capabilities remain available on `/v1/capabilities`.
- **Latest-Wins Superseding (`X-Supersede-Key`)**
  - On lanes with `supersede_enabled: true`, arriving with a newer request on the same `X-Supersede-Key` immediately cancels any older queued **or in-flight** request (closing the upstream connection and returning HTTP `409 Conflict` to the stale caller).
- **End-to-End Deadline Enforcement (`X-QoS-Deadline-Ms`)**
  - Drops expired requests in queue (`504 Gateway Timeout`) and clamps upstream read timeouts to the remaining deadline budget.
- **Tag-Gated Capability Routing, Ordered Failover & Circuit Breakers**
  - Map logical capability names (`chat-default`, `fast-control`, `worker-default`, `embeddings`) to ordered backend routes.
  - Enforce backend policy via generic `tags` / `require_tags` (for example `["local"]`, `["zero_retention"]`, `["low_latency"]`, `["vision"]`).
  - Automatic circuit breakers skip degraded backends and recover after cooldown.
- **Streaming SSE + Live Telemetry + Hot Reload**
  - Full SSE pass-through with instant upstream cancellation on client disconnect.
  - `GET /admin/metrics` exposes p50/p95 queue wait, TTFT, total latency, token/cache-hit ratios, failovers, and circuit states by priority, workload, capability, and backend.
  - `POST /admin/reload` reloads `router.json` with zero downtime.

## Architecture

```text
  Realtime Clients (/lanes/realtime/v1)      ──┐
  Interactive UIs  (/lanes/interactive/v1)   ──┼──▶  llm-qos-router (:4000)
  Background Jobs  (/lanes/background/v1)    ──┤       ├── Priority Queue + Reserved P0 Slots
  Batch / Indexing (/lanes/batch/v1)         ──┘       ├── Yield-to-Interactive + Supersede
                                                       └── Tag-Gated Capability Failover
                                                             ├──▶ local-fast    (e.g. small/fast model)
                                                             ├──▶ local-primary (e.g. main local model)
                                                             └──▶ cloud-fallback (optional overflow)
```

## Quick Start

### Local Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .

cp router.example.json router.json
# Edit router.json to point at your OpenAI-compatible backend(s)

export ROUTER_CONFIG_PATH=./router.json
export ROUTER_API_KEY="change-me"
export ROUTER_ADMIN_KEY="change-me-admin"   # optional; defaults to ROUTER_API_KEY
llm-qos-router
```

### Docker / Podman

```bash
docker build -t llm-qos-router:latest .
docker run -d \
  --name llm-qos-router \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  -p 127.0.0.1:4000:4000 \
  -v "$PWD/router.json:/app/router.json:ro" \
  -e ROUTER_CONFIG_PATH=/app/router.json \
  -e ROUTER_API_KEY="change-me" \
  llm-qos-router:latest
```

## API & Headers

### Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness, enabled backends, capability count |
| `GET` | `/v1/models` | Client | All eligible capabilities |
| `GET` | `/lanes/{lane}/v1/models` | Client | Lane-filtered model list (`expose_chat_only` / `allowed_capabilities`) |
| `POST` | `/v1/chat/completions` | Client | Chat completions (also `/lanes/{lane}/v1/chat/completions`) |
| `POST` | `/v1/completions` | Client | Legacy completions (also `/lanes/{lane}/v1/completions`) |
| `POST` | `/v1/embeddings` | Client | Embeddings (also `/lanes/{lane}/v1/embeddings`) |
| `GET` | `/v1/capabilities` | Client | Resolved capability catalog, tags, lanes, circuit states |
| `GET` | `/admin/metrics` | Admin | Live queue, TTFT, token/cache, and circuit-breaker metrics |
| `POST` | `/admin/reload` | Admin | Hot-reload `router.json` from disk |

### Request & Response Headers

The header prefix defaults to `X-QoS` and can be customized via `"header_prefix"` in `router.json`.

- **Request headers:** `X-QoS-Priority` (`P0`–`P3`), `X-QoS-Workload`, `X-QoS-Capability`, `X-QoS-Deadline-Ms`, `X-QoS-Prefix-Key`, `X-Supersede-Key` (honored only on lanes with `supersede_enabled: true`).
- **Response headers:** `X-QoS-Backend`, `X-QoS-Resolved-Model`, `X-QoS-Capability`, `X-QoS-Priority`, `X-QoS-Workload`, `X-QoS-Queue-Ms`, `X-QoS-TTFT-Ms`, `X-QoS-Local` (`1` or `0`).

## Configuration

See [`router.example.json`](router.example.json) for a complete annotated example. Backend credentials are referenced strictly by environment variable name (`api_key_env`) so secrets never live in `router.json`.

## Running Tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

## License

MIT
