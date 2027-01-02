"""OpenAI-compatible HTTP server around a Router.

POST /v1/chat/completions   answer a chat request (non-streaming)
GET  /v1/models             the served model name
GET  /healthz               the process is up
GET  /readyz                the small model is loaded
GET  /metrics               Prometheus counters

Each response carries a "midflight" object and an x-midflight-route header saying which model
answered. Prompts and answers are never logged.
"""
import hmac
import logging
import threading
import time
import uuid

from .fallback import FallbackError

log = logging.getLogger("midflight")


def create_app(router_factory, model_name="midflight", api_key=None):
    """router_factory: a Router, or a zero-argument callable that builds one (loaded in the background
    so /healthz answers while the model downloads)."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, PlainTextResponse

    app = FastAPI(title="MidFlight", version=__import__("midflight").__version__)
    state = {"router": None, "error": None}
    lock = threading.Lock()
    counts = {"small": 0, "large": 0, "flagged": 0, "errors": 0, "small_tokens": 0}

    def load():
        try:
            state["router"] = router_factory() if callable(router_factory) else router_factory
            log.info("small model loaded, ready")
        except Exception as e:  # reported on /readyz
            state["error"] = f"{type(e).__name__}: {e}"
            log.exception("could not load the router")

    if callable(router_factory):
        threading.Thread(target=load, daemon=True).start()
    else:
        load()

    def check_key(request):
        if not api_key:
            return
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {api_key}".encode()):
            raise HTTPException(401, "missing or wrong API key")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if state["router"] is not None:
            return {"status": "ready"}
        if state["error"]:
            return JSONResponse({"status": "error", "error": state["error"]}, status_code=500)
        return JSONResponse({"status": "loading"}, status_code=503)

    @app.get("/v1/models")
    def models(request: Request):
        check_key(request)
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "midflight"}]}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        lines = ["# TYPE midflight_requests_total counter"]
        for r in ("small", "large", "flagged"):
            lines.append(f'midflight_requests_total{{route="{r}"}} {counts[r]}')
        lines += ["# TYPE midflight_errors_total counter", f"midflight_errors_total {counts['errors']}",
                  "# TYPE midflight_small_tokens_total counter", f"midflight_small_tokens_total {counts['small_tokens']}"]
        return "\n".join(lines) + "\n"

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        check_key(request)
        body = await request.json()
        if body.get("stream"):
            raise HTTPException(400, "streaming is not supported yet; send stream=false")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages must be a non-empty list")
        router = state["router"]
        if router is None:
            raise HTTPException(503, "the small model is still loading; check /readyz")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        t0 = time.perf_counter()

        def run():
            with lock:        # one request at a time on the GPU
                return router.generate(messages, max_tokens)

        import anyio
        try:
            res = await anyio.to_thread.run_sync(run)
        except FallbackError as e:
            counts["errors"] += 1
            log.warning("flagged request could not be sent to the large model: %s", e)
            raise HTTPException(502, f"the answer was flagged and the large model failed: {e}")
        counts[res.route] += 1
        counts["small_tokens"] += res.small_tokens
        log.info("route=%s small_tokens=%d checkpoint=%s score=%s seconds=%.2f", res.route,
                 res.small_tokens, res.checkpoint, None if res.score is None else round(res.score, 3),
                 time.perf_counter() - t0)
        if res.route == "large":
            usage = res.large_usage
        else:
            usage = {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.small_tokens if res.route == "small" else 0}
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        payload = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
            "created": int(time.time()), "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": res.text},
                         "finish_reason": "stop"}],
            "usage": {k: int(usage.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "midflight": {"route": res.route, "small_tokens": res.small_tokens, "checkpoint": res.checkpoint,
                          "score": res.score, "alpha": float(router.alpha)},
        }
        return JSONResponse(payload, headers={"x-midflight-route": res.route})

    return app
