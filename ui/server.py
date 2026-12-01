"""FastAPI backend for the KVOpt Speed Lab & Context Visualizer (http://127.0.0.1:11436)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Query
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .presets import build_presets
from .runner import LocalModelManager, list_local_models, pick_default_model

UI_DIR = Path(__file__).resolve().parent
KVOPT_ROOT = UI_DIR.parent
STATIC_DIR = UI_DIR / "static"
KVOPT_BIN = Path(os.environ.get("KVOPT_BIN", str(KVOPT_ROOT / "target" / "release" / "kvopt")))

_model_manager = LocalModelManager()


# =========================================================================
# Pydantic request models (tolerant of minor frontend/preset field aliases)
# =========================================================================


class SegmentIn(BaseModel):
    id: str = ""
    role: str = "rag"
    title: str | None = None
    text: str | None = None
    content: str | None = None
    pinned: bool = False
    is_sink: bool = False
    turn: int = 0
    tokens: int | None = None

    def resolved_text(self) -> str:
        return (self.text if self.text is not None else self.content) or ""


class OptimizeRequest(BaseModel):
    segments: list[SegmentIn] = Field(default_factory=list)
    prev_segments: list[SegmentIn] = Field(default_factory=list)
    query: str = ""
    budget: int = Field(default=1200, ge=64, le=131072)
    model: str | None = None
    model_params_b: float | None = None
    mode: Literal["deterministic", "hybrid"] = "deterministic"
    ai_endpoint: str | None = None


class RunCompareRequest(BaseModel):
    model_id: str | None = None
    segments: list[SegmentIn] = Field(default_factory=list)
    prev_segments: list[SegmentIn] = Field(default_factory=list)
    query: str = ""
    budget: int = Field(default=1200, ge=64, le=131072)
    model: str | None = None
    model_profile: str | None = None
    model_params_b: float | None = None
    mode: Literal["deterministic", "hybrid"] = "deterministic"
    ai_endpoint: str | None = None
    max_tokens: int = Field(default=128, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    warm_cache: bool = True


# =========================================================================
# Helpers: invoking the real Rust+C++ `kvopt` binary
# =========================================================================


def _normalize_model_profile(
    model: str | None = None,
    model_profile: str | None = None,
    model_params_b: float | None = None,
) -> str:
    raw = (model or model_profile or "").strip().lower()
    if raw in ("8b", "14b", "32b"):
        return raw
    if model_params_b is not None:
        if model_params_b >= 22.0:
            return "32b"
        if model_params_b >= 10.0:
            return "14b"
        return "8b"
    return "14b"


def _run_kvopt_json(args: list[str], timeout_s: float = 120.0) -> dict[str, Any]:
    if not KVOPT_BIN.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"kvopt binary not found at {KVOPT_BIN}. Build with `cargo build --release`.",
        )
    cmd = [str(KVOPT_BIN), *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail=f"kvopt timed out: {exc}") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to execute kvopt: {exc}") from exc

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise HTTPException(status_code=500, detail=f"kvopt failed: {err_msg}")

    stdout = proc.stdout.strip()
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"kvopt returned non-JSON output ({exc}): {stdout[:400]}",
        ) from exc


def _normalize_role(role: str) -> str:
    r = role.strip().lower()
    mapping = {
        "system": "system",
        "sys": "system",
        "rag": "rag",
        "rag_chunk": "rag",
        "ragchunk": "rag",
        "code": "code",
        "code_block": "code",
        "codeblock": "code",
        "tool": "tool",
        "tool_output": "tool",
        "tooloutput": "tool",
        "history": "history",
        "chat": "history",
        "query": "query",
        "user": "query",
    }
    return mapping.get(r, "rag")


def _est_tokens(text: str) -> int:
    return 0 if not text else max(1, round(len(text) / 4.0))


def _serialize_segment_for_cli(seg: SegmentIn, idx: int) -> dict[str, Any]:
    text = seg.resolved_text()
    out: dict[str, Any] = {
        "id": seg.id or f"seg-{idx}",
        "role": _normalize_role(seg.role),
        "content": text,
        "pinned": bool(seg.pinned),
        "is_sink": bool(seg.is_sink),
        "turn": int(seg.turn),
        "token_count": int(seg.tokens) if seg.tokens and seg.tokens > 0 else _est_tokens(text),
    }
    return out


def _build_cli_input_payload(req: OptimizeRequest | RunCompareRequest) -> dict[str, Any]:
    """Build the JSON document passed to `kvopt optimize --json --input <tmp>`."""
    segments = [_serialize_segment_for_cli(s, i) for i, s in enumerate(req.segments)]
    prev_segments = [_serialize_segment_for_cli(s, i) for i, s in enumerate(req.prev_segments)]

    # Ensure the user query is present as a query segment if provided separately
    query_text = req.query.strip()
    if query_text and not any(s["role"] == "query" for s in segments):
        segments.append(
            {
                "id": "user-query",
                "role": "query",
                "content": query_text,
                "pinned": True,
                "is_sink": False,
                "turn": max((s["turn"] for s in segments), default=0) + 1,
                "token_count": _est_tokens(query_text),
            }
        )
    if prev_segments and query_text and not any(s["role"] == "query" for s in prev_segments):
        prev_segments.append(
            {
                "id": "prev-query",
                "role": "query",
                "content": query_text,
                "pinned": True,
                "is_sink": False,
                "turn": max((s["turn"] for s in prev_segments), default=0) + 1,
                "token_count": _est_tokens(query_text),
            }
        )

    payload: dict[str, Any] = {
        "query": query_text,
        "budget": int(req.budget),
        "segments": segments,
    }
    if prev_segments:
        payload["prev_segments"] = prev_segments
    return payload


def _assemble_raw_context(segments: list[SegmentIn]) -> str:
    parts: list[str] = []
    for seg in segments:
        if _normalize_role(seg.role) == "query":
            continue
        text = seg.resolved_text().strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _invoke_optimize(
    req: OptimizeRequest | RunCompareRequest,
    model_profile: str,
) -> dict[str, Any]:
    cli_payload = _build_cli_input_payload(req)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="kvopt_ui_in_",
            delete=False,
            encoding="utf-8",
        ) as fp:
            json.dump(cli_payload, fp)
            tmp_path = fp.name

        args = [
            "optimize",
            "--json",
            "--input",
            tmp_path,
            "--model",
            model_profile,
            "--budget",
            str(int(req.budget)),
            "--mode",
            req.mode,
        ]
        if req.ai_endpoint:
            args.extend(["--ai-endpoint", req.ai_endpoint])

        result = _run_kvopt_json(args, timeout_s=60.0)
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    raw_context = _assemble_raw_context(req.segments)
    raw_prompt = (
        f"{raw_context}\n\nUser Query: {req.query.strip()}"
        if req.query.strip()
        else raw_context
    )
    opt_prompt = str(result.get("optimized_prompt") or "")
    result.setdefault("raw_prompt", raw_prompt)
    result.setdefault("raw_tokens", _est_tokens(raw_prompt))
    result.setdefault("optimized_tokens", _est_tokens(opt_prompt))
    return result


# =========================================================================
# FastAPI app & routes
# =========================================================================


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        _model_manager.close()


app = FastAPI(
    title="KVOpt Speed Lab & Context Visualizer",
    version="0.1.0",
    lifespan=_lifespan,
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "testserver"],
)


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    models = list_local_models(_model_manager.active_model_id)
    return {
        "status": "ok",
        "kvopt_binary": str(KVOPT_BIN),
        "kvopt_binary_exists": KVOPT_BIN.is_file(),
        "models_count": len(models),
        "active_model_id": _model_manager.active_model_id,
    }


@app.get("/api/models")
async def api_models(
    model: str = Query(default="14b", description="Hardware allocation profile: 8b | 14b | 32b"),
) -> dict[str, Any]:
    profile = _normalize_model_profile(model=model)
    models = await asyncio.to_thread(list_local_models, _model_manager.active_model_id)
    hardware = await asyncio.to_thread(_run_kvopt_json, ["hw-info", "--json", "--model", profile])
    default_model = pick_default_model(models)
    return {
        "hardware": hardware,
        "models": models,
        "default_model": default_model,
        "active_model_id": _model_manager.active_model_id or default_model,
    }


@app.get("/api/presets")
async def api_presets() -> dict[str, Any]:
    return {"presets": build_presets()}


@app.post("/api/optimize")
async def api_optimize(req: OptimizeRequest) -> dict[str, Any]:
    profile = _normalize_model_profile(model=req.model, model_params_b=req.model_params_b)
    return await asyncio.to_thread(_invoke_optimize, req, profile)


@app.post("/api/run-compare")
async def api_run_compare(req: RunCompareRequest) -> dict[str, Any]:
    models = list_local_models(_model_manager.active_model_id)
    if not models:
        raise HTTPException(status_code=404, detail="No local models discovered on this machine.")

    model_id = req.model_id or pick_default_model(models)
    selected_entry = next(
        (m for m in models if model_id in (m["id"], m["name"], m["path"])),
        None,
    )
    if selected_entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    profile = _normalize_model_profile(
        model=req.model,
        model_profile=req.model_profile or selected_entry.get("recommended_profile"),
        model_params_b=req.model_params_b or selected_entry.get("params_b"),
    )

    # 1. Run real KVOpt Rust+C++ optimization & repair
    opt_result = await asyncio.to_thread(_invoke_optimize, req, profile)

    raw_context = _assemble_raw_context(req.segments)
    optimized_context = str(opt_result.get("optimized_prompt") or raw_context)
    query_text = req.query.strip() or "Summarize the key findings from the context above."

    # 2. Run side-by-side Cold vs KVOpt Optimized on the real local model
    try:
        compare = await asyncio.to_thread(
            _model_manager.run_side_by_side,
            selected_entry["id"],
            raw_context,
            optimized_context,
            query_text,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            warm_cache=req.warm_cache,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Local model run failed for {selected_entry['id']}: {exc}",
        ) from exc

    return {
        "model": compare["model"],
        "optimize": opt_result,
        "cold": compare["cold"],
        "optimized": compare["optimized"],
        "speedup": compare["speedup"],
    }


@app.post("/api/run-compare-stream")
async def api_run_compare_stream(req: RunCompareRequest) -> StreamingResponse:
    """Real-time SSE stream of KVOpt optimization + live token-by-token local LLM race."""
    models = list_local_models(_model_manager.active_model_id)
    if not models:
        raise HTTPException(status_code=404, detail="No local models discovered on this machine.")

    model_id = req.model_id or pick_default_model(models)
    selected_entry = next(
        (m for m in models if model_id in (m["id"], m["name"], m["path"])),
        None,
    )
    if selected_entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    profile = _normalize_model_profile(
        model=req.model,
        model_profile=req.model_profile or selected_entry.get("recommended_profile"),
        model_params_b=req.model_params_b or selected_entry.get("params_b"),
    )

    raw_context = _assemble_raw_context(req.segments)
    query_text = req.query.strip() or "Summarize the key findings from the context above."
    raw_tokens_est = _est_tokens(f"{raw_context}\n\n{query_text}")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def _push(payload: dict[str, Any] | None) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, payload)

    def _worker() -> None:
        try:
            _push(
                {
                    "event": "start",
                    "model": selected_entry,
                    "raw_tokens": raw_tokens_est,
                }
            )
            opt_result = _invoke_optimize(req, profile)
            _push({"event": "optimize", "optimization": opt_result})

            optimized_context = str(opt_result.get("optimized_prompt") or raw_context)
            est_opt_tokens = int(opt_result.get("optimized_tokens") or _est_tokens(optimized_context))

            for evt in _model_manager.stream_side_by_side(
                selected_entry["id"],
                raw_context,
                optimized_context,
                query_text,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                warm_cache=req.warm_cache,
                est_raw_tokens=raw_tokens_est,
                est_opt_tokens=est_opt_tokens,
            ):
                _push(evt)
        except Exception as exc:
            _push({"event": "error", "error": str(exc)})
        finally:
            _push(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_generator() -> AsyncIterator[str]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/bench")
async def api_bench() -> dict[str, Any]:
    return await asyncio.to_thread(_run_kvopt_json, ["bench", "--json"], 180.0)


# =========================================================================
# Static frontend routes (serves ui/static/ cleanly at `/` and `/static/`)
# =========================================================================


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return HTMLResponse(
        "<h1>KVOpt Speed Lab</h1><p>Waiting for <code>ui/static/index.html</code>.</p>",
        status_code=200,
    )


@app.get("/styles.css")
async def serve_styles():
    p = STATIC_DIR / "styles.css"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="styles.css not found")
    return FileResponse(p, media_type="text/css")


@app.get("/app.js")
async def serve_app_js():
    p = STATIC_DIR / "app.js"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(p, media_type="application/javascript")


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
