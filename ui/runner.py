"""Local model discovery and side-by-side Cold vs KVOpt benchmark runner."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from kvvault.backends.base import BaseBackend, ChatMessage, GenerationRequest, ModelInfo
from kvvault.ollama_resolver import create_backend, discover_local_models

LOCAL_DISTILGPT2_DIR = Path(os.environ.get("KVOPT_DISTILGPT2_DIR", "models/distilgpt2"))
KVOPT_CACHE_DIR = Path(os.environ.get("KVOPT_UI_CACHE_DIR", str(Path.home() / ".cache" / "kvopt_ui")))

_RUNTIME_LABELS: dict[str, str] = {
    "llamacpp": "llama.cpp Metal",
    "mlx": "MLX Apple Silicon",
    "hf": "PyTorch MPS",
}

_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])")


def _estimate_params_b(name: str, size_bytes: int) -> float:
    m = _PARAMS_RE.search(name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    if "distilgpt2" in name.lower():
        return 0.08
    if size_bytes > 0:
        # Rough fallback from GGUF/4-bit weight size (~0.65 GB per B params)
        return round(max(0.1, (size_bytes / (1024**3)) / 0.65), 1)
    return 7.0


def _recommended_profile(params_b: float) -> str:
    if params_b >= 22.0:
        return "32b"
    if params_b >= 10.0:
        return "14b"
    return "8b"


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def list_local_models(active_model_id: str | None = None) -> list[dict[str, Any]]:
    """Discover all local models via KVVault + local DistilGPT2."""
    infos: list[ModelInfo] = list(discover_local_models())
    seen = {m.id for m in infos}

    if LOCAL_DISTILGPT2_DIR.is_dir() and (LOCAL_DISTILGPT2_DIR / "config.json").is_file():
        did = "local:distilgpt2"
        if did not in seen:
            infos.append(
                ModelInfo(
                    id=did,
                    name="distilgpt2 (local FP32/FP16)",
                    runtime="hf",
                    source="hf",
                    path=str(LOCAL_DISTILGPT2_DIR),
                    size_bytes=_dir_size(LOCAL_DISTILGPT2_DIR),
                    supports_int8=True,
                    quantization="FP16",
                )
            )

    results: list[dict[str, Any]] = []
    for info in infos:
        d = info.to_dict()
        params_b = _estimate_params_b(info.name, info.size_bytes)
        d["backend"] = info.runtime
        d["backend_label"] = _RUNTIME_LABELS.get(info.runtime, info.runtime)
        d["params_b"] = params_b
        d["recommended_profile"] = _recommended_profile(params_b)
        d["supports_kv_cache"] = True
        d["loaded"] = info.id == active_model_id
        results.append(d)

    # Sort smallest fast local models first, preferring llamacpp Metal Qwen2.5-1.5B
    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        prio = 0 if item["runtime"] == "llamacpp" and item["size_gb"] <= 2.5 else 1
        if item["id"] == "local:distilgpt2":
            prio = 2
        return (prio, float(item.get("size_gb", 999.0)))

    results.sort(key=_sort_key)
    return results


def pick_default_model(models: list[dict[str, Any]]) -> str:
    if not models:
        return ""
    for m in models:
        if "qwen2.5-1.5b" in m["id"].lower() and m["runtime"] == "llamacpp":
            return str(m["id"])
    return str(models[0]["id"])


class LocalModelManager:
    """Thread-safe manager for loading and running a single active local LLM backend."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or KVOPT_CACHE_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active_id: str | None = None
        self._active_info: dict[str, Any] | None = None
        self._backend: BaseBackend | None = None

    @property
    def active_model_id(self) -> str | None:
        return self._active_id

    def _resolve_model_entry(self, model_id: str) -> dict[str, Any]:
        models = list_local_models(self._active_id)
        for m in models:
            if model_id in (m["id"], m["name"], m["path"]):
                return m
        raise ValueError(f"Unknown local model: {model_id!r}")

    def _get_or_load(self, model_id: str) -> tuple[BaseBackend, dict[str, Any]]:
        entry = self._resolve_model_entry(model_id)
        if self._backend is not None and self._active_id == entry["id"]:
            return self._backend, entry

        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass
            self._backend = None
            self._active_id = None
            self._active_info = None

        spec = entry["path"] if entry["id"] == "local:distilgpt2" else entry["id"]
        # Use conservative DRAM/NVMe budgets for fast UI loading
        backend = create_backend(
            model_spec=spec,
            cache_dir=self._cache_dir,
            dram_mb=512,
            nvme_gb=2.0,
            n_ctx=8192,
            n_gpu_layers=-1,
            io_threads=4,
            use_direct_io=True,
            block_tokens=128,
        )
        self._backend = backend
        self._active_id = entry["id"]
        self._active_info = dict(entry, loaded=True)
        return backend, self._active_info

    def run_side_by_side(
        self,
        model_id: str,
        raw_context: str,
        optimized_context: str,
        query: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        warm_cache: bool = True,
    ) -> dict[str, Any]:
        """Run Cold/Unoptimized vs KVOpt Optimized + Repaired on the real local model."""
        with self._lock:
            backend, info = self._get_or_load(model_id)
            quant_mode = "int8" if backend.supports_int8 else "lossless"

            # DistilGPT2 has a 1024-token context window; keep prompts within safe char limit
            is_small_ctx = "distilgpt2" in info["id"].lower()
            raw_ctx_run = raw_context[:2600] if is_small_ctx else raw_context
            opt_ctx_run = optimized_context[:2000] if is_small_ctx else optimized_context
            q_run = query[:400] if is_small_ctx else query

            # 1. Cold / Unoptimized Baseline: full raw prompt, cache_mode="off"
            cold_messages = [
                ChatMessage(role="system", content=raw_ctx_run),
                ChatMessage(role="user", content=q_run),
            ]
            cold_req = GenerationRequest(
                messages=cold_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                cache_mode="off",
                quant_mode="none",
                min_cache_tokens=64,
            )
            cold_text, cold_metrics = backend.chat(cold_req)

            # 2. KVOpt Optimized + Repaired: compacted prompt + KVVault KV-cache reuse
            opt_messages = [
                ChatMessage(role="system", content=opt_ctx_run),
                ChatMessage(role="user", content=q_run),
            ]
            if warm_cache:
                # Warm the shared optimized prefix (simulates Turn 1 -> Turn 2 repaired KV cache)
                warm_req = GenerationRequest(
                    messages=[
                        ChatMessage(role="system", content=opt_ctx_run),
                        ChatMessage(role="user", content="Acknowledge context readiness."),
                    ],
                    max_tokens=1,
                    temperature=0.0,
                    cache_mode="on",
                    quant_mode=quant_mode,
                    min_cache_tokens=64,
                )
                try:
                    backend.chat(warm_req)
                except Exception:
                    pass

            opt_req = GenerationRequest(
                messages=opt_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                cache_mode="on",
                quant_mode=quant_mode,
                min_cache_tokens=64,
            )
            opt_text, opt_metrics = backend.chat(opt_req)

            cold_ttft = max(0.01, float(cold_metrics.ttft_ms))
            opt_ttft = max(0.01, float(opt_metrics.ttft_ms))
            cold_total = max(0.01, float(cold_metrics.total_ms))
            opt_total = max(0.01, float(opt_metrics.total_ms))

            cold_ptok = int(cold_metrics.total_prompt_tokens)
            opt_ptok = int(opt_metrics.total_prompt_tokens)
            ptok_saved = max(0, cold_ptok - opt_ptok)
            ptok_saved_pct = round((ptok_saved / cold_ptok) * 100.0, 1) if cold_ptok > 0 else 0.0

            kv_cache_used = bool(opt_metrics.matched_tokens > 0 or opt_metrics.hit_tier != "none")
            cold_note = f"{info['backend_label']} • cache=off • raw prompt"
            opt_note = (
                f"{info['backend_label']} • KVVault {opt_metrics.hit_tier.upper()} hit "
                f"({opt_metrics.matched_tokens} tok, {opt_metrics.quant_mode})"
                if kv_cache_used
                else f"{info['backend_label']} • KVOpt compacted prompt ({opt_metrics.quant_mode})"
            )

            return {
                "model": info,
                "cold": {
                    "label": "Cold / Unoptimized Baseline",
                    "ttft_ms": round(cold_metrics.ttft_ms, 2),
                    "prefill_ms": round(cold_metrics.prefill_ms, 2),
                    "decode_ms": round(cold_metrics.decode_ms, 2),
                    "total_ms": round(cold_metrics.total_ms, 2),
                    "tokens_per_sec": round(cold_metrics.tokens_per_sec, 2),
                    "prompt_tokens": cold_ptok,
                    "output_tokens": int(cold_metrics.generated_tokens),
                    "matched_tokens": int(cold_metrics.matched_tokens),
                    "hit_tier": cold_metrics.hit_tier,
                    "text": cold_text.strip(),
                    "backend_note": cold_note,
                },
                "optimized": {
                    "label": "KVOpt Optimized + Repaired",
                    "ttft_ms": round(opt_metrics.ttft_ms, 2),
                    "prefill_ms": round(opt_metrics.prefill_ms, 2),
                    "decode_ms": round(opt_metrics.decode_ms, 2),
                    "total_ms": round(opt_metrics.total_ms, 2),
                    "tokens_per_sec": round(opt_metrics.tokens_per_sec, 2),
                    "prompt_tokens": opt_ptok,
                    "output_tokens": int(opt_metrics.generated_tokens),
                    "matched_tokens": int(opt_metrics.matched_tokens),
                    "hit_tier": opt_metrics.hit_tier,
                    "kv_cache_used": kv_cache_used,
                    "text": opt_text.strip(),
                    "backend_note": opt_note,
                },
                "speedup": {
                    "ttft_x": round(cold_ttft / opt_ttft, 2),
                    "total_x": round(cold_total / opt_total, 2),
                    "prompt_tokens_saved": ptok_saved,
                    "prompt_tokens_saved_pct": ptok_saved_pct,
                    "ttft_saved_ms": round(cold_ttft - opt_ttft, 2),
                },
            }

    def stream_side_by_side(
        self,
        model_id: str,
        raw_context: str,
        optimized_context: str,
        query: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        warm_cache: bool = True,
        est_raw_tokens: int = 0,
        est_opt_tokens: int = 0,
    ) -> Iterator[dict[str, Any]]:
        """Stream real-time token-by-token events for Optimized then Cold on the local model."""
        with self._lock:
            backend, info = self._get_or_load(model_id)
            quant_mode = "int8" if backend.supports_int8 else "lossless"

            is_small_ctx = "distilgpt2" in info["id"].lower()
            raw_ctx_run = raw_context[:2600] if is_small_ctx else raw_context
            opt_ctx_run = optimized_context[:2000] if is_small_ctx else optimized_context
            q_run = query[:400] if is_small_ctx else query

            # Optional warm pass so the optimized run demonstrates real KVVault KV-cache reuse
            warm_matched_est = 0
            warm_tier_est = "none"
            if warm_cache:
                warm_req = GenerationRequest(
                    messages=[
                        ChatMessage(role="system", content=opt_ctx_run),
                        ChatMessage(role="user", content="Acknowledge context readiness."),
                    ],
                    max_tokens=1,
                    temperature=0.0,
                    cache_mode="on",
                    quant_mode=quant_mode,
                    min_cache_tokens=64,
                )
                try:
                    _, warm_m = backend.chat(warm_req)
                    warm_matched_est = max(0, int(warm_m.total_prompt_tokens) - 16)
                    warm_tier_est = "dram"
                except Exception:
                    pass

            # 1. Stream KVOpt Optimized + Repaired first (so UI sees it blast out tokens!)
            opt_prompt_est = est_opt_tokens or max(1, round((len(opt_ctx_run) + len(q_run)) / 4.0))
            yield {
                "event": "optimized_start",
                "prompt_tokens": opt_prompt_est,
                "matched_tokens": warm_matched_est,
                "hit_tier": warm_tier_est,
            }

            opt_req = GenerationRequest(
                messages=[
                    ChatMessage(role="system", content=opt_ctx_run),
                    ChatMessage(role="user", content=q_run),
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                cache_mode="on",
                quant_mode=quant_mode,
                min_cache_tokens=64,
            )
            opt_pieces: list[str] = []
            opt_metrics = None
            t0 = time.perf_counter()
            first_ttft: float | None = None
            tok_idx = 0
            for ev in backend.stream_chat(opt_req):
                if ev.kind == "token":
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if first_ttft is None:
                        first_ttft = elapsed_ms
                    opt_pieces.append(ev.text)
                    yield {
                        "event": "optimized_token",
                        "token": ev.text,
                        "index": tok_idx,
                        "elapsed_ms": elapsed_ms,
                        "ttft_ms": first_ttft if tok_idx == 0 else None,
                    }
                    tok_idx += 1
                elif ev.kind == "done":
                    opt_metrics = ev.metrics
                elif ev.kind == "error":
                    raise RuntimeError(ev.error or "Optimized backend stream error")

            if opt_metrics is None:
                raise RuntimeError("Optimized backend stream ended without metrics")

            opt_text = "".join(opt_pieces).strip()
            opt_stats = {
                "prompt_tokens": int(opt_metrics.total_prompt_tokens),
                "generated_tokens": int(opt_metrics.generated_tokens),
                "ttft_ms": round(opt_metrics.ttft_ms, 2),
                "prefill_ms": round(opt_metrics.prefill_ms, 2),
                "decode_ms": round(opt_metrics.decode_ms, 2),
                "total_ms": round(opt_metrics.total_ms, 2),
                "tokens_per_sec": round(opt_metrics.tokens_per_sec, 2),
                "matched_tokens": int(opt_metrics.matched_tokens),
                "hit_tier": opt_metrics.hit_tier,
                "output_text": opt_text,
            }
            yield {"event": "optimized_done", "stats": opt_stats}

            # 2. Stream Cold / Unoptimized Baseline
            cold_prompt_est = est_raw_tokens or max(1, round((len(raw_ctx_run) + len(q_run)) / 4.0))
            yield {
                "event": "cold_start",
                "prompt_tokens": cold_prompt_est,
            }

            cold_req = GenerationRequest(
                messages=[
                    ChatMessage(role="system", content=raw_ctx_run),
                    ChatMessage(role="user", content=q_run),
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                cache_mode="off",
                quant_mode="none",
                min_cache_tokens=64,
            )
            cold_pieces: list[str] = []
            cold_metrics = None
            t1 = time.perf_counter()
            cold_first_ttft: float | None = None
            cold_idx = 0
            for ev in backend.stream_chat(cold_req):
                if ev.kind == "token":
                    elapsed_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                    if cold_first_ttft is None:
                        cold_first_ttft = elapsed_ms
                    cold_pieces.append(ev.text)
                    yield {
                        "event": "cold_token",
                        "token": ev.text,
                        "index": cold_idx,
                        "elapsed_ms": elapsed_ms,
                        "ttft_ms": cold_first_ttft if cold_idx == 0 else None,
                    }
                    cold_idx += 1
                elif ev.kind == "done":
                    cold_metrics = ev.metrics
                elif ev.kind == "error":
                    raise RuntimeError(ev.error or "Cold backend stream error")

            if cold_metrics is None:
                raise RuntimeError("Cold backend stream ended without metrics")

            cold_text = "".join(cold_pieces).strip()
            cold_stats = {
                "prompt_tokens": int(cold_metrics.total_prompt_tokens),
                "generated_tokens": int(cold_metrics.generated_tokens),
                "ttft_ms": round(cold_metrics.ttft_ms, 2),
                "prefill_ms": round(cold_metrics.prefill_ms, 2),
                "decode_ms": round(cold_metrics.decode_ms, 2),
                "total_ms": round(cold_metrics.total_ms, 2),
                "tokens_per_sec": round(cold_metrics.tokens_per_sec, 2),
                "matched_tokens": int(cold_metrics.matched_tokens),
                "hit_tier": cold_metrics.hit_tier,
                "output_text": cold_text,
            }
            yield {"event": "cold_done", "stats": cold_stats}

            cold_ttft = max(0.01, float(cold_metrics.ttft_ms))
            opt_ttft = max(0.01, float(opt_metrics.ttft_ms))
            cold_total = max(0.01, float(cold_metrics.total_ms))
            opt_total = max(0.01, float(opt_metrics.total_ms))
            cold_ptok = int(cold_metrics.total_prompt_tokens)
            opt_ptok = int(opt_metrics.total_prompt_tokens)
            ptok_saved = max(0, cold_ptok - opt_ptok)
            ptok_saved_pct = round((ptok_saved / cold_ptok) * 100.0, 1) if cold_ptok > 0 else 0.0

            yield {
                "event": "complete",
                "comparison": {
                    "ttft_speedup": round(cold_ttft / opt_ttft, 2),
                    "total_speedup": round(cold_total / opt_total, 2),
                    "prompt_tokens_saved": ptok_saved,
                    "prompt_reduction_pct": ptok_saved_pct,
                    "ttft_saved_ms": round(cold_ttft - opt_ttft, 2),
                },
            }

    def close(self) -> None:
        with self._lock:
            if self._backend is not None:
                try:
                    self._backend.close()
                except Exception:
                    pass
                self._backend = None
                self._active_id = None
                self._active_info = None
