"""Optional out-of-tree adapter using KVVault's public Python API."""

from pathlib import Path

import torch


class VaultPrefix:
    def __init__(self, config, method, block, scratch, model_key):
        from kvvault import KVLayout, QuantMode, TieredKVCache

        self.method = method
        self.model_key = model_key
        self.block = block
        self.path = Path(scratch) / "trial.slab"
        self.layout = KVLayout(config.n_layer, config.n_head, config.n_embd // config.n_head,
                               block, torch.float32)
        self.quant = QuantMode.INT8_SYMMETRIC if method.endswith("int8") else QuantMode.NONE
        self.cache = self.open(recover=False, cache_type=TieredKVCache)
        self.stage_write_bytes = 0

    def open(self, recover, cache_type):
        return cache_type(
            layout=self.layout, nvme_path=self.path,
            dram_capacity_bytes=256 * 1024**2 if self.method == "vault-dram" else 0,
            nvme_capacity_bytes=64 * 1024**2, quant_mode=self.quant,
            use_direct_io=False, recover_existing=recover, async_write_behind=False)

    def stage(self, token_ids, cache):
        blocks = len(token_ids) // self.block
        if blocks == 0:
            return 0
        self.cache.store_prefix(token_ids, cache, model_id=self.model_key, skip_cached_prefix=False)
        if self.method != "vault-dram":
            self.cache.flush()
            self.stage_write_bytes = self.cache.stats().bytes_written_nvme
            cache_type = type(self.cache)
            self.cache.close()
            self.cache = self.open(recover=True, cache_type=cache_type)
        stats = self.cache.stats()
        return stats.raw_bytes_stored if self.method == "vault-dram" else stats.compressed_bytes_stored

    def load(self, token_ids, device):
        return self.cache.load_prefix(token_ids, device=device, model_id=self.model_key)

    def close(self):
        self.cache.close()
        self.path.unlink(missing_ok=True)
