"""KVOpt C-FFI (libkvopt_bridge) adapter implementing the kv-cache-bench VaultPrefix interface.

Uses ctypes to call into KVOpt's C++20/ARM64 NEON bridge (`kvopt_ffi.h`) directly,
supporting DRAM, lossless NVMe, INT8 NVMe, and partial-prefix replay arms without
modifying the original kv-cache-bench harness.
"""

from __future__ import annotations

import ctypes
import sys
import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers.cache_utils import DynamicCache

# ---------------------------------------------------------------------------
# C ABI definitions matching cpp/include/kvopt_ffi.h
# ---------------------------------------------------------------------------

KVOPT_OK = 0
KVOPT_ERR_NOT_FOUND = -3

KVOPT_DTYPE_FP16 = 0
KVOPT_DTYPE_BF16 = 1
KVOPT_DTYPE_FP32 = 2

KVOPT_QUANT_NONE = 0
KVOPT_QUANT_INT8_SYMMETRIC = 1
KVOPT_QUANT_INT4_SYMMETRIC = 2
KVOPT_QUANT_LOSSLESS_LZ4 = 3

KVOPT_TIER_NONE = 0
KVOPT_TIER_DRAM = 1
KVOPT_TIER_NVME = 2


class KvoptBlockKey(ctypes.Structure):
    _fields_ = [
        ("lo", ctypes.c_uint64),
        ("hi", ctypes.c_uint64),
    ]


class KvoptEngineConfig(ctypes.Structure):
    _fields_ = [
        ("nvme_path", ctypes.c_char_p),
        ("dram_bytes", ctypes.c_size_t),
        ("nvme_bytes", ctypes.c_size_t),
        ("block_raw_bytes", ctypes.c_size_t),
        ("quant_mode", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("quant_group_size", ctypes.c_uint32),
        ("io_threads", ctypes.c_uint32),
        ("use_direct_io", ctypes.c_bool),
        ("recover_existing", ctypes.c_bool),
        ("async_write_behind", ctypes.c_bool),
    ]


class KvoptEngineStats(ctypes.Structure):
    _fields_ = [
        ("dram_hits", ctypes.c_uint64),
        ("nvme_hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("puts", ctypes.c_uint64),
        ("dram_evictions", ctypes.c_uint64),
        ("nvme_evictions", ctypes.c_uint64),
        ("bytes_written_nvme", ctypes.c_uint64),
        ("bytes_read_nvme", ctypes.c_uint64),
        ("raw_bytes_stored", ctypes.c_uint64),
        ("compressed_bytes_stored", ctypes.c_uint64),
        ("dram_blocks", ctypes.c_uint64),
        ("nvme_blocks", ctypes.c_uint64),
        ("dram_bytes", ctypes.c_uint64),
        ("nvme_bytes", ctypes.c_uint64),
        ("async_writes_enqueued", ctypes.c_uint64),
        ("async_writes_completed", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("compression_ratio", ctypes.c_double),
    ]


class KvoptDriftMetrics(ctypes.Structure):
    _fields_ = [
        ("l2_norm_a", ctypes.c_float),
        ("l2_norm_b", ctypes.c_float),
        ("l2_diff", ctypes.c_float),
        ("relative_l2_error", ctypes.c_float),
        ("cosine_similarity", ctypes.c_float),
        ("max_abs_diff", ctypes.c_float),
        ("mean_abs_diff", ctypes.c_float),
    ]


_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
_DEFAULT_DYLIB = Path(__file__).resolve().parents[2] / "cpp" / "build" / "python" / f"libkvopt_bridge{_SUFFIX}"
_LIB_CACHE: Optional[ctypes.CDLL] = None


def load_kvopt_lib(path: Optional[Path] = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and path is None:
        return _LIB_CACHE

    lib_path = Path(path or os.environ.get("KVOPT_BRIDGE_LIB", _DEFAULT_DYLIB))
    if not lib_path.exists():
        raise FileNotFoundError(
            f"libkvopt_bridge shared library not found at {lib_path}. "
            "Build the CMake bridge in cpp/build first."
        )

    lib = ctypes.CDLL(str(lib_path))

    lib.kvopt_engine_create.argtypes = [
        ctypes.POINTER(KvoptEngineConfig),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.kvopt_engine_create.restype = ctypes.c_void_p

    lib.kvopt_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.kvopt_engine_destroy.restype = None

    lib.kvopt_engine_put_block.argtypes = [
        ctypes.c_void_p,
        KvoptBlockKey,
        KvoptBlockKey,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.kvopt_engine_put_block.restype = ctypes.c_int32

    lib.kvopt_engine_get_block.argtypes = [
        ctypes.c_void_p,
        KvoptBlockKey,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.kvopt_engine_get_block.restype = ctypes.c_int32

    lib.kvopt_engine_has_block.argtypes = [ctypes.c_void_p, KvoptBlockKey]
    lib.kvopt_engine_has_block.restype = ctypes.c_bool

    lib.kvopt_engine_prefetch_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(KvoptBlockKey),
        ctypes.c_size_t,
    ]
    lib.kvopt_engine_prefetch_blocks.restype = ctypes.c_uint64

    lib.kvopt_engine_consume_prefetch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(KvoptBlockKey),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.kvopt_engine_consume_prefetch.restype = ctypes.c_int32

    lib.kvopt_engine_flush.argtypes = [ctypes.c_void_p]
    lib.kvopt_engine_flush.restype = ctypes.c_int32

    lib.kvopt_engine_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(KvoptEngineStats),
    ]
    lib.kvopt_engine_stats.restype = ctypes.c_int32

    lib.kvopt_compute_block_key.argtypes = [
        KvoptBlockKey,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint8,
    ]
    lib.kvopt_compute_block_key.restype = KvoptBlockKey

    lib.kvopt_has_neon_simd.argtypes = []
    lib.kvopt_has_neon_simd.restype = ctypes.c_bool

    lib.kvopt_kv_drift_metrics_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(KvoptDriftMetrics),
    ]
    lib.kvopt_kv_drift_metrics_f32.restype = ctypes.c_int32

    if path is None:
        _LIB_CACHE = lib
    return lib


@dataclass
class LoadInfo:
    load_time_ms: float
    dram_blocks: int
    nvme_blocks: int


class _EngineHandle:
    """Thin wrapper exposing `.stats()` matching VaultPrefix.cache.stats()."""

    def __init__(self, lib: ctypes.CDLL, ptr: ctypes.c_void_p):
        self._lib = lib
        self.ptr = ptr

    def stats(self) -> KvoptEngineStats:
        s = KvoptEngineStats()
        rc = self._lib.kvopt_engine_stats(self.ptr, ctypes.byref(s))
        if rc != KVOPT_OK:
            raise RuntimeError(f"kvopt_engine_stats failed with code {rc}")
        return s

    def flush(self) -> None:
        rc = self._lib.kvopt_engine_flush(self.ptr)
        if rc != KVOPT_OK:
            raise RuntimeError(f"kvopt_engine_flush failed with code {rc}")

    def close(self) -> None:
        if self.ptr:
            self._lib.kvopt_engine_destroy(self.ptr)
            self.ptr = None


class KVOptPrefix:
    """Drop-in replacement for VaultPrefix backed by KVOpt's C++20/NEON bridge."""

    def __init__(self, config, method: str, block: int, scratch, model_key: str):
        self.lib = load_kvopt_lib()
        self.method = method
        self.model_key = model_key
        self.model_salt = int.from_bytes(
            hashlib.blake2b(model_key.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        self.block = block
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.block_raw_bytes = self.n_layer * 2 * self.n_head * self.block * self.head_dim * 4
        self.path = Path(scratch) / "kvopt_trial.slab"
        self.quant_mode = (
            KVOPT_QUANT_INT8_SYMMETRIC if method.endswith("int8") else KVOPT_QUANT_NONE
        )
        self.use_prefetch = os.environ.get("KVOPT_USE_PREFETCH", "1") != "0"
        self.cache = self._open(recover=False)
        self.stage_write_bytes = 0

    def _open(self, recover: bool) -> _EngineHandle:
        cfg = KvoptEngineConfig(
            nvme_path=str(self.path).encode("utf-8"),
            dram_bytes=256 * 1024**2 if self.method == "vault-dram" else 0,
            nvme_bytes=64 * 1024**2,
            block_raw_bytes=self.block_raw_bytes,
            quant_mode=self.quant_mode,
            dtype=KVOPT_DTYPE_FP32,
            quant_group_size=32,
            io_threads=4,
            use_direct_io=False,
            recover_existing=recover,
            async_write_behind=False,
        )
        err_buf = ctypes.create_string_buffer(512)
        ptr = self.lib.kvopt_engine_create(ctypes.byref(cfg), err_buf, len(err_buf))
        if not ptr:
            raise RuntimeError(f"kvopt_engine_create failed: {err_buf.value.decode('utf-8', 'replace')}")
        return _EngineHandle(self.lib, ptr)

    def _chain_keys(self, token_ids: list[int], num_blocks: int) -> list[KvoptBlockKey]:
        keys: list[KvoptBlockKey] = []
        parent = KvoptBlockKey(0, 0)
        tok_arr_type = ctypes.c_int64 * self.block
        for b in range(num_blocks):
            start = b * self.block
            tok_arr = tok_arr_type(*token_ids[start : start + self.block])
            key = self.lib.kvopt_compute_block_key(
                parent, tok_arr, self.block, self.model_salt, KVOPT_DTYPE_FP32
            )
            keys.append(key)
            parent = key
        return keys

    def stage(self, token_ids: list[int], cache: DynamicCache) -> int:
        num_blocks = len(token_ids) // self.block
        if num_blocks == 0:
            return 0

        usable = num_blocks * self.block
        # Pack all layers into contiguous [num_blocks, n_layer, 2, n_head, block, head_dim] on CPU FP32
        layer_tensors = []
        for layer in cache.layers:
            k = layer.keys[0, :, :usable, :].detach().to("cpu", dtype=torch.float32)
            v = layer.values[0, :, :usable, :].detach().to("cpu", dtype=torch.float32)
            # [2, n_head, num_blocks, block, head_dim]
            kv = torch.stack((k, v), dim=0).view(2, self.n_head, num_blocks, self.block, self.head_dim)
            layer_tensors.append(kv)
        # [n_layer, 2, n_head, num_blocks, block, head_dim] -> [num_blocks, n_layer, 2, n_head, block, head_dim]
        packed = torch.stack(layer_tensors, dim=0).permute(3, 0, 1, 2, 4, 5).contiguous()

        keys = self._chain_keys(token_ids, num_blocks)
        parent = KvoptBlockKey(0, 0)
        base_ptr = packed.data_ptr()
        for b, key in enumerate(keys):
            rc = self.lib.kvopt_engine_put_block(
                self.cache.ptr,
                key,
                parent,
                ctypes.c_void_p(base_ptr + b * self.block_raw_bytes),
                self.block_raw_bytes,
            )
            if rc != KVOPT_OK:
                raise RuntimeError(f"kvopt_engine_put_block failed at block {b}: rc={rc}")
            parent = key

        if self.method != "vault-dram":
            self.cache.flush()
            self.stage_write_bytes = int(self.cache.stats().bytes_written_nvme)
            self.cache.close()
            self.cache = self._open(recover=True)

        stats = self.cache.stats()
        return int(stats.raw_bytes_stored if self.method == "vault-dram" else stats.compressed_bytes_stored)

    def load(self, token_ids: list[int], device):
        t0 = time.perf_counter()
        num_blocks = len(token_ids) // self.block
        if num_blocks == 0:
            return None, 0, LoadInfo((time.perf_counter() - t0) * 1000.0, 0, 0)

        keys = self._chain_keys(token_ids, num_blocks)
        # Find longest contiguous cached prefix
        hit_blocks = 0
        for key in keys:
            if self.lib.kvopt_engine_has_block(self.cache.ptr, key):
                hit_blocks += 1
            else:
                break

        if hit_blocks == 0:
            return None, 0, LoadInfo((time.perf_counter() - t0) * 1000.0, 0, 0)

        buf = torch.empty(
            (hit_blocks, self.n_layer, 2, self.n_head, self.block, self.head_dim),
            dtype=torch.float32,
        )
        base_ptr = buf.data_ptr()
        dram_blocks = 0
        nvme_blocks = 0
        matched_blocks = 0

        if self.use_prefetch and self.method != "vault-dram" and hit_blocks > 1:
            keys_arr = (KvoptBlockKey * hit_blocks)(*keys[:hit_blocks])
            dsts_arr = (ctypes.c_void_p * hit_blocks)(
                *(base_ptr + b * self.block_raw_bytes for b in range(hit_blocks))
            )
            tiers_arr = (ctypes.c_uint8 * hit_blocks)()
            handle = self.lib.kvopt_engine_prefetch_blocks(self.cache.ptr, keys_arr, hit_blocks)
            if handle != 0:
                rc = self.lib.kvopt_engine_consume_prefetch(
                    self.cache.ptr,
                    handle,
                    keys_arr,
                    dsts_arr,
                    hit_blocks,
                    self.block_raw_bytes,
                    tiers_arr,
                )
                if rc != KVOPT_OK:
                    raise RuntimeError(f"kvopt_engine_consume_prefetch failed: rc={rc}")
                for b in range(hit_blocks):
                    tier = tiers_arr[b]
                    if tier == KVOPT_TIER_DRAM:
                        dram_blocks += 1
                        matched_blocks += 1
                    elif tier == KVOPT_TIER_NVME:
                        nvme_blocks += 1
                        matched_blocks += 1
                    else:
                        break
            else:
                # Fallback to sequential get_block if prefetch returned 0
                matched_blocks, dram_blocks, nvme_blocks = self._load_sequential(
                    keys[:hit_blocks], base_ptr
                )
        else:
            matched_blocks, dram_blocks, nvme_blocks = self._load_sequential(
                keys[:hit_blocks], base_ptr
            )

        if matched_blocks == 0:
            return None, 0, LoadInfo((time.perf_counter() - t0) * 1000.0, 0, 0)

        matched_rows = matched_blocks * self.block
        # Unpack [matched_blocks, n_layer, 2, n_head, block, head_dim]
        # -> [n_layer, 2, 1, n_head, matched_rows, head_dim]
        unpacked = (
            buf[:matched_blocks]
            .permute(1, 2, 3, 0, 4, 5)
            .reshape(self.n_layer, 2, 1, self.n_head, matched_rows, self.head_dim)
            .contiguous()
        )
        if str(device) != "cpu":
            unpacked = unpacked.to(device)

        out_cache = DynamicCache()
        for l in range(self.n_layer):
            out_cache.update(unpacked[l, 0], unpacked[l, 1], l)

        load_ms = (time.perf_counter() - t0) * 1000.0
        return out_cache, matched_rows, LoadInfo(load_ms, dram_blocks, nvme_blocks)

    def _load_sequential(self, keys: list[KvoptBlockKey], base_ptr: int) -> tuple[int, int, int]:
        dram_blocks = 0
        nvme_blocks = 0
        matched_blocks = 0
        tier = ctypes.c_uint8(0)
        for b, key in enumerate(keys):
            rc = self.lib.kvopt_engine_get_block(
                self.cache.ptr,
                key,
                ctypes.c_void_p(base_ptr + b * self.block_raw_bytes),
                self.block_raw_bytes,
                ctypes.byref(tier),
            )
            if rc != KVOPT_OK:
                break
            if tier.value == KVOPT_TIER_DRAM:
                dram_blocks += 1
            elif tier.value == KVOPT_TIER_NVME:
                nvme_blocks += 1
            else:
                break
            matched_blocks += 1
        return matched_blocks, dram_blocks, nvme_blocks

    def close(self) -> None:
        self.cache.close()
        self.path.unlink(missing_ok=True)
