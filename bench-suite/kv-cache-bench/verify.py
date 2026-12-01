"""Verify completed benchmark artifacts and optionally compare a second run."""
import argparse
import csv
import json
import math
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise SystemExit(f"Verification failed: {detail}")


def load(path):
    manifest = json.loads((path / "manifest.json").read_text())
    args = manifest["args"]
    rows = [json.loads(line) for line in (path / "raw.jsonl").read_text().splitlines()]
    expected = len(args["lengths"]) * len(args["methods"]) * len(args["modes"]) * args["repeats"]
    cases = {r["case"] for r in rows}
    require(manifest["complete"] and len(rows) == manifest["requests"] == expected * len(cases)
            and bool(cases), "incomplete request matrix")
    with (path / "summary.csv").open() as handle:
        summary = list(csv.DictReader(handle))
    require(len(summary) == expected // args["repeats"], "incomplete summary matrix")
    keyed = {(r["case"], r["length"], r["method"], r["mode"], r["repeat"]): r for r in rows}
    require(len(keyed) == len(rows), "duplicate request identity")
    return manifest, keyed


def verify(manifest, rows, atol):
    args = manifest["args"]
    exact = {"cold", "no-cache", "hit", "replay", "rebuild", "vault-dram",
             "vault-nvme", "vault-partial"}
    for key, r in rows.items():
        _, n, method, mode, _ = key
        steps = args["steps"]
        matched = r["matched_prefix_rows"]
        require(len(r["decode_step_ms"]) == steps - 1 and all(t > 0 for t in r["decode_step_ms"]), key)
        require(r["ttft_ms"] > 0 and math.isclose(r["latency_ms"],
                r["ttft_ms"] + sum(r["decode_step_ms"])), key)
        require(r["rss_peak_sampled_bytes"] >= r["rss_start_bytes"] > 0, key)
        require(r["matmul_flops_proxy"] > 0 and r["forwards"] == steps, key)
        require(r["finite_logits"] and len(r["predicted_token_ids"]) == steps, key)
        if method in exact and mode == "teacher":
            require(r["reference_max_abs_logit_delta"] <= atol, (key, r["reference_max_abs_logit_delta"]))
        if method == "no-cache":
            require(r["active_kv_peak_retained_bytes"] == 0, key)
            require(r["model_input_tokens"] == n * steps + steps * (steps - 1) // 2, key)
        if method == "hit":
            require(matched == n - 1 and r["model_input_tokens"] == steps, key)
            require(r["active_kv_final_bytes"] * (n - 1) == r["prefix_payload_bytes"] * (n + steps - 1), key)
        if method == "window":
            require(r["active_kv_final_bytes"] * (n - 1) == r["prefix_payload_bytes"] *
                    min(args["window"], n + steps - 1), key)
        if method == "replay":
            repaired = n - 1 - r["fault_span"][0]
            require(r["repair_tokens"] == repaired and r["model_input_tokens"] == repaired + steps, key)
        if method == "rebuild":
            require(r["repair_tokens"] == n - 1 and r["model_input_tokens"] == n + steps - 1, key)
        if method.startswith("vault-"):
            prefix = min(n - 2, int((n - 1) * args["depth"])) if method == "vault-partial" else n - 1
            blocks = prefix // args["block"]
            got = r["vault_dram_blocks"] if method == "vault-dram" else r["vault_nvme_blocks"]
            require(got == blocks and matched == blocks * args["block"], key)
            require(r["model_input_tokens"] == n - matched + steps - 1, key)
            if blocks and method != "vault-dram":
                require(r["vault_read_bytes"] > 0 and r["vault_stage_write_bytes"] > 0, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--atol", type=float, default=0.001)
    args = parser.parse_args()
    manifest, rows = load(args.run)
    verify(manifest, rows, args.atol)
    if args.compare:
        other_manifest, other = load(args.compare)
        verify(other_manifest, other, args.atol)
        for field in ("workload_sha256", "model_revision", "local_model_file_sha256", "code_sha256"):
            require(manifest[field] == other_manifest[field], field)
        require(rows.keys() == other.keys(), "different request identities")
        exact_fields = ("predicted_token_ids", "model_input_tokens", "causal_attention_pairs_per_layer",
                        "active_kv_final_bytes", "repair_tokens", "target_token_accuracy")
        float_fields = ("reference_max_abs_logit_delta", "reference_kl_nats", "target_nll_nats")
        for key, r in rows.items():
            require(all(r[f] == other[key][f] for f in exact_fields), key)
            require(all(a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-7))
                        for a, b in ((r[f], other[key][f]) for f in float_fields)), key)
    print(f"Verified {len(rows)} requests with exact-arm logit tolerance {args.atol:g}"
          + (" and matched a second run" if args.compare else ""))


if __name__ == "__main__":
    main()
