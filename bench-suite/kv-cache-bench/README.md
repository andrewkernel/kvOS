# KV-cache benchmark suite

See the [verified CPU results](../runs/README.md) for measurements and raw data.

A standalone GPT-2 inference harness for paired measurements of latency, cache memory, compute work and output quality. The [research brief](RESEARCH.md) covers prior work, three contribution candidates, and integration points at a pinned KVVault commit.

## Run

Use Python 3.11–3.13 and install the pinned direct dependencies. The supplied lock captures the full Python package versions from the verified Apple Silicon CPU environment. The default checkpoint is [DistilGPT2 at a fixed Hugging Face revision](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa). The first run downloads around 353 MB of model weights. A local directory with the same config, tokenizer, and safetensors is supported via `--model PATH`. Local files are fingerprinted in the manifest.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --output runs/quick --lengths 128 512 --cases 2 --repeats 2
python verify.py runs/quick
```

To replicate the Python environment on macOS ARM64, install from `requirements-macos-arm64.lock`.

Run the default six prompts or supply JSONL records with unique `id`, `prompt`, and `continuation` strings. Use at least `--steps` continuation tokens; the tokenizer must preserve the supplied boundary. The harness prepends repeatable filler to reach the exact requested length. It uses batch one, eager FP32 attention, deterministic greedy decoding, and a fixed step count even after EOS. This version supports standard GPT-2 architecture checkpoints using Transformers 4.56.2. CPU is the reference platform; CUDA and MPS have device synchronization paths. CUDA records allocator peaks. There is no separate MPS allocator peak, and sign-bit injection is disabled on MPS.

```sh
for fault in zero sign stale; do
  for depth in 0.1 0.5 0.9; do
    python benchmark.py --output "runs/$fault-$depth" --fault "$fault" --depth "$depth" \
      --lengths 128 512 896 --block 16 --window 64 --steps 8 --repeats 5
    python verify.py "runs/$fault-$depth"
  done
done
```

The verifier checks the request matrix, exact-arm logit tolerance, cache byte and work invariants, reported hit tiers and read counters. `python verify.py runs/first --compare runs/second` also compares deterministic quality and work for matching request identities. Latency and process memory may naturally differ.

## Experiment arms

| Arm | Request behavior |
| --- | --- |
| `cold` | Run full prompt prefill, then use all KV rows in decode. |
| `no-cache` | Recompute the full token history for each generated token. |
| `hit` | Load an already available FP32 prefix in memory and process the final prompt token. This is the numerical reference. |
| `window` | Keep only the last W rows at each decode boundary, preserving absolute input positions. The original prefix is staged in full. |
| `int8` | Store one signed byte per feature plus one FP32 scale per K/V head and token. Materialize FP32 once per request and decode with full KV. |
| `damaged` | Use the unchecked altered prefix. Zero or sign-invert K and V in an all-layer row span, or generate a stale prefix with deterministic same-length token substitutions and use its downstream stale states. These are synthetic conditions. |
| `replay` | With the first affected row known, keep rows strictly before it and causally replay the suffix, including the final prompt token. |
| `rebuild` | Discard the entire staged prefix and run full prefill. |
| `vault-dram` | Use the native KVVault public API to store and load complete FP32 blocks from DRAM. |
| `vault-nvme` and `vault-nvme-int8` | Use native lossless and INT8 NVMe-tier paths respectively. Flush and reopen before measurement; load full blocks and replay the tail. |
| `vault-partial` | Stage only the full blocks before the chosen fault depth. Load the prefix through the public NVMe-tier API and replay the unstored suffix. This creates a known partial hit, with no injected slab corruption. |

The window baseline has no attention-sink logic. The INT8 baseline uses a simple symmetric codec. See the research brief for the differences from the papers and the baselines to add for publication comparisons.

## Enable KVVault

Run this on a supported native build host with a C++20 compiler. Keep the checkout outside this suite and use the same interpreter for the binding and the benchmark.

```sh
python -m pip install cmake==4.5.1 ninja==1.13.2 nanobind==3.1.0
git clone https://github.com/andrewkernel/kvvault.git kvvault-checkout
git -C kvvault-checkout checkout --detach 64603d9223bbfe7f7b4da9c4db708338858590fa
cmake -S kvvault-checkout -B kvvault-build -G Ninja \
  -DPython_EXECUTABLE="$(command -v python)" -DKVVAULT_BUILD_LLAMA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build kvvault-build
ctest --test-dir kvvault-build --output-on-failure
KVVAULT_REVISION="$(git -C kvvault-checkout rev-parse HEAD)" \
PYTHONPATH="$PWD/kvvault-checkout/python" \
python benchmark.py --output runs/vault --methods cold hit replay vault-dram vault-nvme vault-nvme-int8 vault-partial
python verify.py runs/vault
```

Use `--scratch /path/to/existing/directory` to choose the filesystem for the temporary slab. The adapter opens with buffered I/O, so OS page cache can satisfy reads. A reported NVMe-tier hit establishes the code path; it does not establish physical SSD I/O or a cold drive. Store and reopen are outside the measured request. The benchmark creates and cleans up its own unique temporary directory.

## Interpret results

- **Latency:** TTFT includes prefix materialization, first forward and output selection. Inter-token latency and request duration include synchronized model steps and cache policy work. TTFT p95 is across requests; decode p50/p95 pool the decode intervals within a cell. Staging wall time (prefill, codec, scratch-store/flush/reopen and/or synthetic fault setup, as applicable) is reported separately.
- **Memory:** prefix payload is the stored tensor payload, including INT8 scales or KVVault's stored payload counters. Active KV is the logical retained payload after each step. It excludes temporary allocations and weights. RSS peak is sampled every 2 ms, includes the process and resident weights, and may miss short spikes or reflect earlier allocator activity. CUDA peak is PyTorch allocated bytes for the timed request. NVMe counters record the backend's logical byte counts including headers where applicable, without device or filesystem amplification.
- **Compute:** forward calls, model input tokens, causal attention pairs per layer, process CPU time and a model matmul FLOP estimate. The estimate counts two FLOPs per multiply-add, Q/K/V/output projections, MLP, logical causal attention, and the final-token vocabulary projection per call. Dense eager kernels can execute pairs masked by causality. The estimate excludes codec, gather, softmax, normalization, I/O and allocator arithmetic. CPU time includes CPU work in the process; it is not accelerator utilization, energy, or dollar cost.
- **Accuracy:** teacher forcing compares each next-token prediction at an identical history. It records target top-1 accuracy, target NLL/perplexity, agreement and KL against clean logits. Greedy mode feeds predictions back and records positionwise agreement and exact continuation match against the supplied text. A single continuation is a diagnostic, since several completions may be valid. Use a task dataset and scorer before treating it as application accuracy.
- **Comparability:** pair on case, prompt length, mode and repeat. Repeats measure measurement variability; independent cases are the unit for quality confidence intervals. The default fixture is small, repeated filler is synthetic, and its tail percentiles are descriptive. There is no continuous batching, concurrent I/O calibration, hardware fault detection, or claim of state-of-the-art performance.

Each completed directory contains `raw.jsonl` (one row per request), `summary.csv` (per-cell means and descriptive percentiles), and `manifest.json` (settings, hardware/runtime metadata and input fingerprints). `complete: false` marks an interrupted run.
