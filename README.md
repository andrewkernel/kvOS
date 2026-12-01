# kvOS

kvOS is a Rust and C++20 research prototype for reusing KV-cache blocks after a prompt changes. It plans which blocks to keep or rebuild, adjusts the rotary positions of moved blocks, and stores them through [KVVault](https://github.com/andrewkernel/kvvault).

## What the benchmarks show

**Synthetic repair demo.** After a 128-token insertion into a 4,096-token fixture, the planner scheduled 384 tokens for recomputation and shifted 3,328 cached rows. The repaired attention output had 0.01434 relative L2 error against the synthetic clean reference, down from 0.36601 with unshifted keys (**25.5× lower**). These are generated KV tensors with a Qwen2.5-14B-shaped profile. The FLOP percentages printed by the CLI are analytical estimates. They do not establish Qwen inference speed or answer accuracy.

**Real-model prefix reuse.** In the [DistilGPT2 runs](bench-suite/runs/README.md), the Python harness called the C++ storage bridge to load reusable KV and ran the remaining tokens through the model. At 512 prompt tokens, the observed greedy mean time to first token was about 15 ms with a warm buffered NVMe-tier prefix versus 81 ms for cold prefill, with matching greedy tokens on the three fixture prompts. This comparison excludes cache staging. It does not establish a speedup over stock KVVault. The Rust repair planner did not run in this experiment.

## Build and run on Apple Silicon

Requires Git, Rust/Cargo, CMake 3.20+, Ninja, and a C++20 compiler (Apple Clang via Xcode Command Line Tools works). The library and build steps below use the KVVault revision from the experiments.

```sh
git clone https://github.com/andrewkernel/kvOS.git
git clone https://github.com/andrewkernel/kvvault.git
git -C kvvault checkout --detach 64603d9223bbfe7f7b4da9c4db708338858590fa
cd kvOS
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
cargo test --locked --workspace
cargo build --locked --release --bin kvopt
./target/release/kvopt bench
```

CMake expects the KVVault checkout as a sibling by default. Use `-DKVVAULT_ROOT=/path/to/kvvault` for a different location. The package name is **kvOS**; the existing executable and crate names use `kvopt`.

## Local visualizer

![kvOS visualizer showing the synthetic context-edit repair map](docs/repair-map.png)

The browser UI runs on your own machine and calls the native CLI. Choose a preset and replay **Prune → Repair → Race**. Prune shows prompt selection, Repair visualizes the synthetic KV plan, and Race starts with a projection. **Run live** compares time to first token for the original and shortened prompts through a local KVVault backend. The live comparison does not apply the repair planner to model KV tensors.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install 'cmake>=3.24' ninja 'nanobind>=2.0' -r bench-suite/kv-cache-bench/requirements.txt
python -m pip install --no-build-isolation -e ../kvvault
cmake -S ../kvvault -B ../kvvault/build-kvos -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DKVVAULT_BUILD_TESTS=OFF -DPython_EXECUTABLE="$(command -v python)"
cmake --build ../kvvault/build-kvos
bash ui/launch.sh
```

Open `http://127.0.0.1:11436`. Install any optional dependencies needed by the model runtime you select. A local DistilGPT2 directory can be discovered by setting `KVOPT_DISTILGPT2_DIR`. See the [KVVault backend setup](https://github.com/andrewkernel/kvvault) for additional runtimes. The visualizer is intended for loopback use.

## Reproduce the Python benchmark

With the CMake bridge built and the Python packages from [requirements.txt](bench-suite/kv-cache-bench/requirements.txt) installed, run from this repository root:

```sh
KVVAULT_REVISION="$(git -C ../kvvault rev-parse HEAD)" \
  python bench-suite/kv-cache-bench/run_kvopt_bench.py --output runs/kvOS \
    --lengths 128 512 --cases 3 --steps 6 --repeats 2
python bench-suite/kv-cache-bench/verify.py runs/kvOS
```

The first run downloads the pinned DistilGPT2 weights. The suite records TTFT, decode latency, sampled RSS, cache bytes, model work, and quality relative to a clean reference. See the [benchmark instructions](bench-suite/kv-cache-bench/README.md) for workloads and metrics and the [research notes](bench-suite/kv-cache-bench/RESEARCH.md) for related work.

## Code map

- `crates/kvopt-repair` aligns old and new blocks and plans reuse, position shifts, and recomputation around edits.
- `crates/kvopt-engine` executes the repair fixture and compares attention outputs.
- `crates/kvopt-hw` and `crates/kvopt-prioritizer` explore cache placement and prompt selection.
- `cpp` and `crates/kvopt-ffi` provide the C++ bridge, Apple Silicon kernels, and Rust bindings.
- `bench-suite` contains the real-model harness and archived runs. `ui` is the local visualizer.

kvOS uses Apache-2.0 as declared in the Rust workspace. KVVault is a separate MIT-licensed dependency.
