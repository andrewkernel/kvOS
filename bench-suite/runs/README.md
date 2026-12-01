# Archived benchmark runs

These runs use real DistilGPT2 FP32 inference on an Apple M5 CPU. Each complete directory includes a manifest, individual request records, and a summary by method, prompt length and scoring mode. Machine-specific paths were removed from the archived manifests. The archived code hashes describe the original harness at collection time.

| Run | Configuration |
| --- | --- |
| [kvopt-full](kvopt-full/summary.csv) | 288 requests with both 128- and 512-token inputs. |
| [paired-kvopt](paired-kvopt/summary.csv) | 72 requests using the C++ storage adapter at 512 tokens. |
| [paired-kvopt-repeat](paired-kvopt-repeat/summary.csv) | Second run of the same 72 requests. |
| [paired-kvvault](paired-kvvault/summary.csv) | 72 requests using the stock KVVault Python adapter. |

At 512 prompt tokens in greedy mode, each method has six measurements across three prompts. Cold prefill averaged 81.25 ms to first token in the first kvOS run; the warm buffered NVMe-tier prefix averaged 15.25 ms with exact observed greedy token agreement. The stock KVVault NVMe-tier average was 15.58 ms, and its p95 was lower in that comparison. This sample does not establish a meaningful lead over the stock backend. Staging was excluded, and the host page cache could satisfy reads.

```sh
python bench-suite/kv-cache-bench/verify.py bench-suite/runs/kvopt-full
python bench-suite/kv-cache-bench/verify.py bench-suite/runs/paired-kvopt \
  --compare bench-suite/runs/paired-kvopt-repeat
```
