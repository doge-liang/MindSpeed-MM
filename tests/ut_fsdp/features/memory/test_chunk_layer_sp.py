"""chunk_layer + SP（chunk-major / Ulysses）单元测试（CPU-only）。

覆盖 SequencePartition 校验与工厂、compute_sequence_partition 的分支判定、
chunk-major 分片/还原的数值正确性与整除守卫，以及调度器在 SP/ring 组合下
的前置校验。

chunk-major 的关键性质：分片按 [num_chunks, sp_size, shard] 组织后取本 rank
子片，故本地序列按 chunk 连续排布；调度器的
start = chunk_idx * (local_seq_len / num_chunks) 恰好命中全局每个 chunk 在本
rank 上的子片。test_chunk_layer.py 与 test_chunk_layer_sp.py 共同看护
chunk_layer 特性。
"""
import pytest
import torch

from mindspeed_mm.fsdp.distributed import parallel_state as parallel_state_mod
from mindspeed_mm.fsdp.distributed.context_parallel import communication as comm_mod
from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
    SequencePartition,
    _chunk_major_local_shard,
    _restore_chunk_major_order,
    compute_sequence_partition,
    get_sequence_partition,
    set_sequence_partition,
)
from mindspeed_mm.fsdp.features.memory.chunk_layer import _make_chunk_scheduler


class _FakeParallelState:
    """Minimal stand-in for ParallelState (only the fields these paths read)."""

    def __init__(self, *, ring=1, ulysses=1):
        self.ring_attention_size = ring
        self.ulysses_parallel_size = ulysses

    def is_cp_enable(self):
        return self.ring_attention_size * self.ulysses_parallel_size > 1

    def is_ulysses_enable(self):
        return self.ulysses_parallel_size > 1

    def is_ring_enable(self):
        return self.ring_attention_size > 1


class _Config:
    def __init__(self, chunks=1, types=()):
        self.chunk_layer_chunks = chunks
        self.chunk_layer_types = types


def _make_scheduler(chunks):
    unit = torch.nn.Module()
    unit.chunk_layer_chunks = chunks
    unit.layer_idx = 0
    unit.layer_type = "full_attention"
    unit._chunk_layer_original_forward = unit.forward
    return _make_chunk_scheduler(unit, lambda *a, **k: None, swap_cache=None)


class TestSequencePartition:
    """序列分区描述对象：工厂、默认值与校验"""

    def test_chunk_major_factory(self):
        partition = SequencePartition.chunk_major(4)
        assert partition.mode == "chunk_major"
        assert partition.num_chunks == 4

    def test_defaults_are_contiguous(self):
        partition = SequencePartition()
        assert partition.mode == "contiguous"
        assert partition.num_chunks == 1

    def test_invalid_mode_rejected(self):
        with pytest.raises(ValueError, match="unsupported sequence partition mode"):
            SequencePartition(mode="striped")

    def test_nonpositive_chunks_rejected(self):
        with pytest.raises(ValueError, match="must be positive"):
            SequencePartition(num_chunks=0)


class TestSetGetSequencePartition:
    """当前 forward 的分区状态可存取并复原"""

    def test_set_and_get_roundtrip(self):
        original = get_sequence_partition()
        try:
            partition = SequencePartition.chunk_major(3)
            set_sequence_partition(partition)
            assert get_sequence_partition() is partition
        finally:
            set_sequence_partition(original)


class TestComputeSequencePartition:
    """分支判定：仅在 CP + Ulysses + 多 chunk + 有 layer_types 时启用 chunk_major"""

    def _compute(self, monkeypatch, *, ring=1, ulysses=1, config=None):
        # compute_sequence_partition 依赖 communication 模块自身导入的引用
        monkeypatch.setattr(
            comm_mod,
            "get_parallel_state",
            lambda: _FakeParallelState(ring=ring, ulysses=ulysses),
        )
        return compute_sequence_partition(config or _Config())

    def test_cp_disabled_returns_none(self, monkeypatch):
        assert self._compute(monkeypatch) is None

    def test_ulysses_chunked_returns_chunk_major(self, monkeypatch):
        result = self._compute(
            monkeypatch, ulysses=2, config=_Config(chunks=4, types=("full_attention",))
        )
        assert result.mode == "chunk_major"
        assert result.num_chunks == 4

    def test_ulysses_without_chunks_returns_contiguous(self, monkeypatch):
        result = self._compute(
            monkeypatch, ulysses=2, config=_Config(chunks=1, types=("full_attention",))
        )
        assert result.mode == "contiguous"

    def test_ulysses_without_types_returns_contiguous(self, monkeypatch):
        result = self._compute(monkeypatch, ulysses=2, config=_Config(chunks=4, types=()))
        assert result.mode == "contiguous"

    def test_ring_only_returns_contiguous(self, monkeypatch):
        result = self._compute(
            monkeypatch, ring=2, config=_Config(chunks=4, types=("full_attention",))
        )
        assert result.mode == "contiguous"


class TestChunkMajorSharding:
    """chunk-major 分片与还原：数值正确性与整除守卫"""

    @staticmethod
    def _global(seq_len):
        return torch.arange(seq_len, dtype=torch.float32).reshape(1, seq_len, 1)

    def test_local_shard_selects_one_slice_per_global_chunk(self):
        seq_len, world, chunks = 8, 2, 2
        x = self._global(seq_len)
        rank0 = _chunk_major_local_shard(x, 0, world, dim=1, num_chunks=chunks)
        rank1 = _chunk_major_local_shard(x, 1, world, dim=1, num_chunks=chunks)
        assert rank0.flatten().tolist() == [0.0, 1.0, 4.0, 5.0]
        assert rank1.flatten().tolist() == [2.0, 3.0, 6.0, 7.0]
        assert rank0.shape == (1, seq_len // world, 1)

    def test_gather_then_restore_recovers_global_order(self):
        seq_len, world, chunks = 12, 3, 2
        x = self._global(seq_len)
        shards = [
            _chunk_major_local_shard(x, rank, world, dim=1, num_chunks=chunks)
            for rank in range(world)
        ]
        gathered = torch.cat(shards, dim=1)
        restored = _restore_chunk_major_order(gathered, world, dim=1, num_chunks=chunks)
        assert torch.equal(restored, x)

    def test_batch_and_feature_dims_preserved(self):
        x = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
        local = _chunk_major_local_shard(x, 1, 2, dim=1, num_chunks=2)
        assert local.shape == (2, 4, 3)
        gathered = torch.cat(
            [_chunk_major_local_shard(x, r, 2, dim=1, num_chunks=2) for r in range(2)], dim=1
        )
        assert torch.equal(_restore_chunk_major_order(gathered, 2, dim=1, num_chunks=2), x)

    def test_shard_requires_divisibility(self):
        x = self._global(7)
        with pytest.raises(ValueError, match="divisible by"):
            _chunk_major_local_shard(x, 0, 2, dim=1, num_chunks=2)

    def test_restore_requires_divisibility(self):
        x = self._global(7)
        with pytest.raises(ValueError, match="divisible by"):
            _restore_chunk_major_order(x, 2, dim=1, num_chunks=2)


class TestChunkMajorSchedulerEquivalence:
    """调度器按本地 chunk 边界切片时，取到的正是全局每个 chunk 在本 rank 上的子片"""

    def test_local_chunk_slice_matches_rank_portion(self):
        seq_len, world, chunks = 12, 3, 2
        x = torch.arange(seq_len, dtype=torch.float32).reshape(1, seq_len, 1)
        local_shard = seq_len // (world * chunks)
        global_chunk = seq_len // chunks
        for rank in range(world):
            local = _chunk_major_local_shard(x, rank, world, dim=1, num_chunks=chunks)
            for chunk_idx in range(chunks):
                # 调度器对本地序列的切片
                start = chunk_idx * local_shard
                local_slice = local[:, start:start + local_shard, :]
                # 全局 chunk 中属于本 rank 的那一段
                lo = chunk_idx * global_chunk + rank * local_shard
                expected = x[:, lo:lo + local_shard, :]
                assert torch.equal(local_slice, expected)


class TestSchedulerSpGuards:
    """调度器在 SP/ring 组合下的前置校验（在触碰设备前抛出）"""

    def test_ring_attention_rejected(self, monkeypatch):
        monkeypatch.setattr(
            parallel_state_mod,
            "get_parallel_state",
            lambda: _FakeParallelState(ring=2, ulysses=1),
        )
        scheduler = _make_scheduler(chunks=4)
        with pytest.raises(ValueError, match="supports Ulysses only"):
            scheduler(torch.randn(1, 8, 2), (None, None))

    def test_ulysses_indivisible_sequence_rejected(self, monkeypatch):
        monkeypatch.setattr(
            parallel_state_mod,
            "get_parallel_state",
            lambda: _FakeParallelState(ring=1, ulysses=2),
        )
        scheduler = _make_scheduler(chunks=4)
        with pytest.raises(ValueError, match="must be divisible by chunk_layer_chunks"):
            scheduler(torch.randn(1, 6, 2), (None, None))
