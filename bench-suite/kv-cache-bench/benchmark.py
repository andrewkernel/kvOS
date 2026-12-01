"""Single-request GPT-2 KV-cache experiments with paired inputs and raw telemetry."""
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import random
import statistics
import tempfile
import threading
import time
from pathlib import Path

import psutil
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.cache_utils import DynamicCache

from vault_adapter import VaultPrefix

MODEL = "distilbert/distilgpt2"
REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
METHODS = ("cold", "no-cache", "hit", "window", "int8", "damaged", "replay", "rebuild",
           "vault-dram", "vault-nvme", "vault-nvme-int8", "vault-partial")
DEFAULT_METHODS = METHODS[:8]


def cache_pairs(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def from_pairs(pairs):
    cache = DynamicCache()
    for index, (key, value) in enumerate(pairs):
        cache.update(key, value, index)
    return cache


def raw_bytes(pairs):
    return sum(t.numel() * t.element_size() for pair in pairs for t in pair)


def sliced(pairs, region):
    return [(k[..., region, :].clone(memory_format=torch.contiguous_format),
             v[..., region, :].clone(memory_format=torch.contiguous_format)) for k, v in pairs]


def encode_int8(t):
    scale = (t.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-12)
    return (t / scale).round().clamp(-127, 127).to(torch.int8), scale


def decode_int8(pair):
    q, scale = pair
    return q.to(scale.dtype) * scale


class RSS:
    def __init__(self):
        self.process = psutil.Process()
        self.start = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.wait(0.002):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


class Trial:
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.input_tokens = self.pairs = self.forwards = 0

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def forward(self, ids, start, cache=None, use_cache=True):
        q = ids.shape[-1]
        past = cache.get_seq_length() if cache is not None else 0
        self.input_tokens += q
        self.pairs += q * past + q * (q + 1) // 2
        self.forwards += 1
        pos = torch.arange(start, start + q, device=self.device).unsqueeze(0)
        return self.model(input_ids=ids, position_ids=pos, past_key_values=cache,
                          use_cache=use_cache, logits_to_keep=1)

    def flops_proxy(self):
        cfg = self.model.config
        h, layers, inner = cfg.n_embd, cfg.n_layer, cfg.n_inner or 4 * cfg.n_embd
        return (2 * layers * (4 * h * h + 2 * h * inner) * self.input_tokens
                + 4 * layers * h * self.pairs + 2 * h * cfg.vocab_size * self.forwards)


def faulted(pairs, start, stop, fault):
    damaged = sliced(pairs, slice(None))
    for pair in damaged:
        for tensor in pair:
            block = tensor[..., start:stop, :]
            if fault == "zero":
                block.zero_()
            else:
                # Flip the IEEE-754 FP32 sign bit in both K and V.
                block.view(torch.int32).bitwise_xor_(-2147483648)
    return damaged


@torch.inference_mode()
def run(model, device, prompt, target, method, mode, args, scratch):
    n, steps = prompt.shape[-1], target.shape[-1]
    trial = Trial(model, device)
    staged, encoded, vault = None, None, None
    storage_bytes, repaired_tokens, discarded_tokens = 0, 0, 0
    start = min(n - 2, int((n - 1) * args.depth))
    stop = min(n - 1, start + args.block)
    prep = Trial(model, device)
    prep.sync()
    t0 = time.perf_counter()
    if method not in ("cold", "no-cache"):
        alt = method in ("damaged", "replay", "rebuild") and args.fault == "stale"
        ids = prompt[:, :-1].clone() if alt else prompt[:, :-1]
        if alt:
            ids[:, start:stop] = (ids[:, start:stop] + 997) % model.config.vocab_size
        staged = cache_pairs(prep.forward(ids, 0).past_key_values)
        storage_bytes = raw_bytes(staged)
        if method in ("damaged", "replay", "rebuild"):
            if not alt:
                staged = faulted(staged, start, stop, args.fault)
        elif method == "int8":
            encoded = [tuple(encode_int8(t) for t in pair) for pair in staged]
            storage_bytes = sum(t.numel() * t.element_size()
                                for layer in encoded for entry in layer for t in entry)
            staged = None
        elif method.startswith("vault-"):
            vault = VaultPrefix(model.config, method, args.block, scratch, args.model_key)
            try:
                stage_tokens = start if method == "vault-partial" else n - 1
                storage_bytes = vault.stage(prompt[:, :stage_tokens].tolist()[0], from_pairs(staged))
            except BaseException:
                vault.close()
                raise
            staged = None
    trial.sync()
    stage_ms = (time.perf_counter() - t0) * 1000

    query = prompt[:, -1:]
    local_cache, first_start, load_ms = None, n - 1, None
    matched, dram, nvme = 0, 0, 0
    vault_read_bytes = vault_write_bytes = None
    rows, picks, step_ms, active = [], [], [], []
    gpu = device.type == "cuda"
    gpu_base = torch.cuda.memory_allocated(device) if gpu else None
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    try:
        with RSS() as rss:
            cpu_start = time.process_time()
            begin = time.perf_counter()
            if vault is not None:
                local_cache, matched, info = vault.load(prompt[:, :-1].tolist()[0], device)
                load_ms, dram, nvme = info.load_time_ms, info.dram_blocks, info.nvme_blocks
                first_start, query = matched, prompt[:, matched:]
                vault_read_bytes = vault.cache.stats().bytes_read_nvme
                vault_write_bytes = vault.stage_write_bytes
                if method == "vault-partial":
                    repaired_tokens = discarded_tokens = n - 1 - matched
            elif method in ("cold", "no-cache", "rebuild"):
                first_start, query = 0, prompt
                repaired_tokens = n - 1 if method == "rebuild" else 0
                discarded_tokens = n - 1 if method == "rebuild" else 0
                staged = None
            elif method == "replay":
                local_cache = from_pairs(sliced(staged, slice(0, start))) if start else None
                first_start, query = start, prompt[:, start:]
                repaired_tokens = discarded_tokens = n - 1 - start
                staged = None
            elif method == "int8":
                local_cache = from_pairs([tuple(decode_int8(entry) for entry in layer)
                                          for layer in encoded])
                matched = n - 1
            else:
                if method == "window":
                    discarded_tokens = max(0, n - 1 - args.window)
                    staged = sliced(staged, slice(-args.window, None))
                matched = n - 1 - discarded_tokens
                local_cache = from_pairs(staged)
                staged = None

            history = prompt
            for i in range(steps):
                out = trial.forward(query, first_start, local_cache, method != "no-cache")
                logits = out.logits[0, -1]
                pred = logits.argmax().reshape(1, 1)
                local_cache = out.past_key_values
                del out
                if method == "window" and local_cache.get_seq_length() > args.window:
                    local_cache = from_pairs(sliced(cache_pairs(local_cache), slice(-args.window, None)))
                trial.sync()
                end = time.perf_counter()
                step_ms.append((end - begin) * 1000)
                rows.append(logits)
                picks.append(pred)
                active.append(raw_bytes(cache_pairs(local_cache)) if local_cache is not None else 0)
                token = target[:, i:i + 1] if mode == "teacher" else pred
                begin = end
                if method == "no-cache":
                    history = torch.cat((history, token), dim=-1)
                    first_start, query = 0, history
                else:
                    first_start, query = n + i, token
            cpu_ms = (time.process_time() - cpu_start) * 1000
        metrics = {
            "ttft_ms": step_ms[0], "decode_step_ms": step_ms[1:],
            "latency_ms": sum(step_ms), "decode_tokens_per_s": 1000 * (steps - 1) / sum(step_ms[1:]),
            "stage_ms_excluded": stage_ms, "stage_model_input_tokens": prep.input_tokens,
            "process_cpu_ms": cpu_ms, "rss_start_bytes": rss.start,
            "rss_peak_sampled_bytes": rss.peak, "rss_growth_sampled_bytes": rss.peak - rss.start,
            "cuda_start_allocated_bytes": gpu_base,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
            "prefix_payload_bytes": storage_bytes, "active_kv_peak_retained_bytes": max(active),
            "active_kv_final_bytes": active[-1], "forwards": trial.forwards,
            "model_input_tokens": trial.input_tokens, "causal_attention_pairs_per_layer": trial.pairs,
            "matmul_flops_proxy": trial.flops_proxy(), "repair_tokens": repaired_tokens,
            "prefix_rows_discarded": discarded_tokens, "vault_load_ms": load_ms,
            "vault_dram_blocks": dram, "vault_nvme_blocks": nvme, "matched_prefix_rows": matched,
            "vault_read_bytes": vault_read_bytes, "vault_stage_write_bytes": vault_write_bytes,
            "fault_span": [start, stop] if method in ("damaged", "replay", "rebuild") else None,
        }
    finally:
        if vault is not None:
            vault.close()
    return metrics, torch.stack(rows).cpu(), torch.cat(picks, dim=-1).cpu().flatten()


def quality(logits, picks, target, ref, mode):
    target = target.cpu().flatten()
    good = bool(torch.isfinite(logits).all())
    matched = int((picks == target).sum())
    result = {"finite_logits": good,
              "target_token_accuracy": matched / len(target) if good else None,
              "continuation_exact_match": int(matched == len(target)) if good else None,
              "reference_token_agreement": float((picks == ref[1]).float().mean()) if good else None,
              "reference_kl_nats": None, "target_nll_nats": None,
              "reference_max_abs_logit_delta": None, "predicted_token_ids": picks.tolist()}
    if good and mode == "teacher":
        q = logits.double().log_softmax(-1)
        p = ref[0].double().log_softmax(-1)
        result.update(reference_kl_nats=float(((p - q) * p.exp()).sum(-1).mean()),
                      target_nll_nats=float(-q.gather(1, target[:, None]).mean()),
                      reference_max_abs_logit_delta=float((logits - ref[0]).abs().max()))
    return result


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p
    a, b = math.floor(index), math.ceil(index)
    return values[a] + (values[b] - values[a]) * (index - a)


def describe(rows, path):
    keys = ("ttft_ms", "latency_ms", "decode_tokens_per_s", "stage_ms_excluded",
            "process_cpu_ms", "rss_peak_sampled_bytes", "rss_growth_sampled_bytes",
            "cuda_peak_allocated_bytes", "prefix_payload_bytes", "active_kv_peak_retained_bytes",
            "model_input_tokens", "matmul_flops_proxy", "target_token_accuracy",
            "continuation_exact_match", "reference_token_agreement", "reference_kl_nats",
            "target_nll_nats", "repair_tokens", "vault_dram_blocks", "vault_nvme_blocks")
    groups = sorted({(r["method"], r["length"], r["mode"]) for r in rows})
    with path.open("w", newline="") as handle:
        fields = ("method", "length", "mode", "requests", "unique_cases", "nonfinite_requests",
                  "ttft_p95_ms", "decode_step_p50_ms", "decode_step_p95_ms", "perplexity",
                  *(f"mean_{key}" for key in keys))
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for method, length, mode in groups:
            selected = [r for r in rows if (r["method"], r["length"], r["mode"]) == (method, length, mode)]
            decode = list(itertools.chain.from_iterable(r["decode_step_ms"] for r in selected))
            means = {}
            for key in keys:
                values = [r[key] for r in selected if r[key] is not None]
                means[f"mean_{key}"] = statistics.fmean(values) if values else None
            nll = means["mean_target_nll_nats"]
            writer.writerow(dict(method=method, length=length, mode=mode, requests=len(selected),
                                 unique_cases=len({r["case"] for r in selected}),
                                 nonfinite_requests=sum(not r["finite_logits"] for r in selected),
                                 ttft_p95_ms=percentile([r["ttft_ms"] for r in selected], 0.95),
                                 decode_step_p50_ms=percentile(decode, 0.5),
                                 decode_step_p95_ms=percentile(decode, 0.95),
                                 perplexity=math.exp(nll) if nll is not None and nll < 700 else None,
                                 **means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--workload", type=Path, default=Path(__file__).with_name("workload.jsonl"))
    parser.add_argument("--scratch", type=Path, help="Existing directory on the volume under test")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=None, help="Required commit SHA for a different model")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--modes", nargs="+", choices=("teacher", "greedy"), default=["teacher", "greedy"])
    parser.add_argument("--fault", choices=("zero", "sign", "stale"), default="zero")
    parser.add_argument("--depth", type=float, default=0.5)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cases", type=int, default=None)
    args = parser.parse_args()
    if (min(args.lengths) < 4 or args.steps < 2 or min(args.block, args.window, args.repeats, args.threads) < 1
            or args.warmups < 0 or not 0 <= args.depth <= 1 or (args.cases is not None and args.cases < 1)):
        parser.error("invalid length, steps, window, block, repeats, threads, warmups, cases or depth")
    if any(len(set(x)) != len(x) for x in (args.lengths, args.methods, args.modes)):
        parser.error("lengths, modes and methods must be unique")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output must be a new or empty directory")

    is_local = Path(args.model).is_dir()
    revision = args.revision or (REVISION if args.model == MODEL else None)
    if not is_local and (revision is None or len(revision) != 40 or
                         any(c not in "0123456789abcdef" for c in revision)):
        parser.error("remote models require a full Hugging Face commit SHA")
    model_hashes = {}
    if is_local:
        for path in sorted(Path(args.model).iterdir()):
            if path.is_file() and path.suffix in (".json", ".txt", ".safetensors"):
                with path.open("rb") as handle:
                    model_hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    args.model_key = f"{args.model if not is_local else 'local'}@{json.dumps(model_hashes) if is_local else revision}:fp32:eager"
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    hf = {"revision": revision} if not is_local else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **hf)
    model = GPT2LMHeadModel.from_pretrained(args.model, use_safetensors=True,
                                           attn_implementation="eager", **hf).to(device).eval()
    if model.dtype != torch.float32:
        model = model.float()
    if max(args.lengths) + args.steps - 1 > model.config.n_positions:
        parser.error(f"positions exceed checkpoint limit {model.config.n_positions}")
    if args.fault == "sign" and device.type == "mps":
        parser.error("use CPU or CUDA for sign-bit injection")

    payload = args.workload.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()][:args.cases]
    if not records or len({r["id"] for r in records}) != len(records):
        parser.error("workload needs at least one record with unique ids")
    fill = tokenizer.encode(" In the background, people went about their daily work.", add_special_tokens=False)
    tasks = []
    for record in records:
        context = tokenizer.encode(record["prompt"], add_special_tokens=False)
        answer = tokenizer.encode(record["continuation"], add_special_tokens=False)
        joint = tokenizer.encode(record["prompt"] + record["continuation"], add_special_tokens=False)
        if not context or len(answer) < args.steps or joint != context + answer:
            parser.error(f"{record['id']}: require a nonempty prompt and at least --steps continuation "
                         "tokens with no tokenizer merge across the prompt boundary")
        for length in args.lengths:
            if len(context) > length:
                parser.error(f"{record['id']}: length {length} shorter than prompt ({len(context)})")
            padding = length - len(context)
            ids = (fill * math.ceil(padding / len(fill)))[:padding] + context
            tasks.append((record["id"], length, torch.tensor([ids], device=device),
                          torch.tensor([answer[:args.steps]], device=device)))

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_revision": revision, "local_model_file_sha256": model_hashes,
        "workload_sha256": hashlib.sha256(payload).hexdigest(),
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("benchmark.py", "vault_adapter.py", "kvopt_adapter.py", "run_kvopt_bench.py")},
        "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "cpu": platform.processor(),
        "cpu_model": os.environ.get("KVBENCH_CPU_MODEL"),
        "logical_cpu_count": os.cpu_count(), "system_memory_bytes": psutil.virtual_memory().total,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(model.dtype), "attention": "eager", "batch": 1,
        "nvme_direct_io": False, "complete": False,
    }
    if any(m.startswith("vault-") for m in args.methods):
        manifest["prefix_adapter"] = VaultPrefix.__name__
        manifest["kvvault_revision"] = os.environ.get("KVVAULT_REVISION")
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    raw_rows = []
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="kvbench-") as scratch, \
         (args.output / "raw.jsonl").open("w") as raw:
        refs = {}
        for case, length, prompt, target in tasks:
            for mode in args.modes:
                for method in args.methods:
                    for _ in range(args.warmups):
                        run(model, device, prompt, target, method, mode, args, scratch)
                refs[(case, length, mode)] = run(model, device, prompt, target, "hit", mode, args, scratch)[1:]
                if not bool(torch.isfinite(refs[(case, length, mode)][0]).all()):
                    raise RuntimeError("Nonfinite clean reference logits")
        plan = [(task, mode, method, rep) for task in tasks for mode in args.modes
                for method in args.methods for rep in range(args.repeats)]
        rng.shuffle(plan)
        for (case, length, prompt, target), mode, method, rep in plan:
            row, logits, picks = run(model, device, prompt, target, method, mode, args, scratch)
            row.update(case=case, length=length, mode=mode, method=method, repeat=rep)
            row.update(quality(logits, picks, target, refs[(case, length, mode)], mode))
            raw.write(json.dumps(row, allow_nan=False) + "\n")
            raw_rows.append(row)
    describe(raw_rows, args.output / "summary.csv")
    manifest["complete"] = True
    manifest["requests"] = len(raw_rows)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(raw_rows)} requests to {args.output}")


if __name__ == "__main__":
    main()
