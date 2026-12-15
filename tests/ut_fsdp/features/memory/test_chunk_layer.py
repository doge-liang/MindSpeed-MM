"""chunk_layer 特性单元测试（CPU-only）。

覆盖 chunk 边界与元数据构造、layer 模块发现与 prepare/finalize 接线、
decoder forward 适配、_ChunkOutputCopy 的写入与梯度语义、ChunkLayerPlan
不可变性，以及调度器进入设备相关路径前的前置校验。

SP（chunk-major / Ulysses）相关用例见 test_chunk_layer_sp.py。
"""
import pytest
import torch

from mindspeed_mm.fsdp.distributed.context_parallel.communication import SequencePartition
from mindspeed_mm.fsdp.features.memory.chunk_layer import (
    ChunkLayerPlan,
    _build_chunk_bounds,
    _build_chunk_infos,
    _ChunkOutputCopy,
    _make_chunk_decoder_forward,
    _make_chunk_scheduler,
    finalize_chunk_layer_modules,
    get_chunk_layer_modules,
    prepare_chunk_layer_modules,
)


class _FakeChunkUnit(torch.nn.Module):
    """Minimal chunk unit exposing the attributes chunk_layer discovery needs."""

    def __init__(
        self,
        chunks=2,
        layer_type="full_attention",
        layer_types=("full_attention",),
        layer_idx=0,
    ):
        super().__init__()
        self.chunk_layer_chunks = chunks
        self.layer_type = layer_type
        self.chunk_layer_types = layer_types
        self.layer_idx = layer_idx
        self.calls = []

    def _forward_chunk_once(self, *args):
        self.calls.append(args)
        return args[0]


class _FakeModel(torch.nn.Module):
    """Model tree with one eligible unit plus two ineligible siblings."""

    def __init__(self):
        super().__init__()
        self.blk = _FakeChunkUnit()
        self.plain = torch.nn.Linear(4, 4)
        self.wrong_type = _FakeChunkUnit(layer_type="gdn", layer_types=("full_attention",))


def _make_scheduler(chunks=4):
    """Build a chunk_layer scheduler over a fake unit (no device touched)."""
    unit = _FakeChunkUnit(chunks=chunks)
    unit._chunk_layer_original_forward = unit.forward
    return unit, _make_chunk_scheduler(unit, lambda *a, **k: None, swap_cache=None)


class TestBuildChunkBounds:
    """chunk 边界切分：等分、余数归末块、非法入参"""

    def test_even_split(self):
        assert _build_chunk_bounds(12, 3) == ((0, 4), (4, 8), (8, 12))

    def test_remainder_absorbed_by_last_chunk(self):
        assert _build_chunk_bounds(10, 3) == ((0, 3), (3, 6), (6, 10))

    def test_zero_chunks_rejected(self):
        with pytest.raises(ValueError, match="greater than zero"):
            _build_chunk_bounds(8, 0)

    def test_sequence_shorter_than_chunks_rejected(self):
        with pytest.raises(ValueError, match="must be at least"):
            _build_chunk_bounds(3, 4)


class TestBuildChunkInfosBsnd:
    """非 packed（BSND）逐 chunk 元数据"""

    def test_per_chunk_metadata(self):
        infos = _build_chunk_infos(None, "bsnd", batch_size=2, sequence_length=8, num_chunks=2)
        assert len(infos) == 2
        first = infos[0]
        assert (first["start"], first["end"], first["length"]) == (0, 4, 4)
        assert first["doc_ranges"] == ()
        assert first["doc_ids"] == (0, 1)
        assert first["local_cu_seqlens"] is None
        assert first["max_local_seqlen"] == 4
        assert first["state_count"] == 2

    def test_carries_last_doc_flag(self):
        infos = _build_chunk_infos(None, "bsnd", batch_size=2, sequence_length=8, num_chunks=2)
        assert infos[0]["carries_last_doc"] is True
        assert infos[1]["carries_last_doc"] is False


class TestBuildChunkInfosTnd:
    """packed（TND）逐 chunk 元数据：doc 重叠、局部 cu_seqlens、续接标记"""

    def test_doc_overlap_and_local_cu_seqlens(self):
        cu = torch.tensor([0, 3, 5, 10], dtype=torch.int64)
        infos = _build_chunk_infos(cu, "tnd", batch_size=1, sequence_length=10, num_chunks=2)
        assert infos[0]["doc_ranges"] == ((0, 3), (3, 5), (5, 10))
        assert infos[0]["doc_ids"] == (0, 1)  # chunk[0:5] 覆盖 doc0/doc1
        assert infos[0]["local_cu_seqlens"].tolist() == [0, 3, 5]
        assert infos[0]["max_local_seqlen"] == 3
        assert infos[0]["state_count"] == 2
        assert infos[1]["doc_ids"] == (2,)
        assert infos[1]["local_cu_seqlens"].tolist() == [0, 5]

    def test_doc_spanning_chunk_boundary_marks_carry(self):
        cu = torch.tensor([0, 4, 10], dtype=torch.int64)
        infos = _build_chunk_infos(cu, "tnd", batch_size=1, sequence_length=10, num_chunks=2)
        # doc1 跨过 chunk0 末端，需续接给下一 chunk
        assert infos[0]["doc_ids"] == (0, 1)
        assert infos[0]["local_cu_seqlens"].tolist() == [0, 4, 5]
        assert infos[0]["carries_last_doc"] is True
        assert infos[1]["carries_last_doc"] is False

    def test_chunk_without_docs_rejected(self):
        # 单边界 cu_seqlens 构造出空的 doc_ranges：任一 chunk 都无归属序列
        cu = torch.tensor([0], dtype=torch.int64)
        with pytest.raises(ValueError, match="overlaps no packed sequence"):
            _build_chunk_infos(cu, "tnd", batch_size=1, sequence_length=6, num_chunks=2)


class TestGetChunkLayerModules:
    """模块发现：仅 chunk>1、layer_type 命中且实现 _forward_chunk_once 的模块入选"""

    def test_selects_only_eligible_modules(self):
        model = _FakeModel()
        found = [name for name, _ in get_chunk_layer_modules(model)]
        assert found == ["blk"]

    def test_default_chunks_is_one(self):
        # 未声明 chunk_layer_chunks 的模块（含根模块）不入选
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        assert get_chunk_layer_modules(model) == []


class TestPrepareFinalizeWiring:
    """decorator 接线：prepare 先装单 chunk decoder，finalize 再造最外层调度"""

    def test_prepare_installs_decoder_and_marks_phase(self):
        model = _FakeModel()
        original = model.blk.forward
        prepare_chunk_layer_modules(model)
        assert model.blk._chunk_layer_patch_phase == "prepared"
        assert model.blk._chunk_layer_original_forward == original
        assert model.blk.forward is not original  # 已替换为 decoder 适配层

    def test_prepare_twice_rejected(self):
        model = _FakeModel()
        prepare_chunk_layer_modules(model)
        with pytest.raises(RuntimeError, match="already patched"):
            prepare_chunk_layer_modules(model)

    def test_finalize_before_prepare_rejected(self):
        model = _FakeModel()
        with pytest.raises(RuntimeError, match="was not prepared"):
            finalize_chunk_layer_modules(model, swap_cache=None)

    def test_finalize_installs_scheduler(self):
        model = _FakeModel()
        prepare_chunk_layer_modules(model)
        decoder = model.blk.forward
        finalize_chunk_layer_modules(model, swap_cache=None)
        assert model.blk._chunk_layer_patch_phase == "finalized"
        assert model.blk._chunk_layer_decoder_forward == decoder
        assert model.blk.forward is not decoder  # 外层调度已覆盖


class TestDecoderForwardAdaptation:
    """_make_chunk_decoder_forward：把通用调用形态映射回模型侧 chunk unit"""

    def test_maps_arguments_to_chunk_unit(self):
        unit = _FakeChunkUnit()
        fwd = _make_chunk_decoder_forward(unit)
        hs = torch.randn(1, 4, 2)
        out = fwd(
            hs, "h1", "h2",
            position_cos="cos", position_sin="sin",
            plan="plan", layer_cache="cache", chunk_idx=3,
            position_ids="pos", cache_position="cp", base_kwargs=None,
        )
        assert out is hs
        (h, pe, plan, layer_cache, chunk_idx, history, position_ids, cache_position, base) = unit.calls[0]
        assert h is hs
        assert pe == ("cos", "sin")
        assert (plan, layer_cache, chunk_idx) == ("plan", "cache", 3)
        assert history == ("h1", "h2")
        assert (position_ids, cache_position) == ("pos", "cp")
        assert base == {}

    def test_rejects_past_key_values(self):
        fwd = _make_chunk_decoder_forward(_FakeChunkUnit())
        with pytest.raises(ValueError, match="cannot use past_key_values"):
            fwd(
                torch.randn(1, 2, 2),
                position_cos=None, position_sin=None,
                plan=None, layer_cache=None, chunk_idx=0,
                past_key_values=object(),
            )


class TestChunkOutputCopy:
    """输出拼接 autograd.Function：分片写入无别名、梯度按分片回传"""

    def test_forward_assembles_disjoint_chunks(self):
        buf = torch.zeros(2, 6, 3)
        chunks = [torch.full((2, 2, 3), float(i + 1)) for i in range(3)]
        out = buf
        for i, chunk in enumerate(chunks):
            out = _ChunkOutputCopy.apply(out, chunk, i * 2, i * 2 + 2)
        for i, chunk in enumerate(chunks):
            assert torch.equal(out[:, i * 2:i * 2 + 2, :], chunk)

    def test_backward_routes_each_chunk_gradient(self):
        buf = torch.zeros(2, 6, 3)
        x0 = torch.randn(2, 2, 3, requires_grad=True)
        x1 = torch.randn(2, 2, 3, requires_grad=True)
        x2 = torch.randn(2, 2, 3, requires_grad=True)
        out = _ChunkOutputCopy.apply(buf, x0, 0, 2)
        out = _ChunkOutputCopy.apply(out, x1, 2, 4)
        out = _ChunkOutputCopy.apply(out, x2, 4, 6)
        grad = torch.randn(2, 6, 3)
        out.backward(grad)
        assert torch.equal(x0.grad, grad[:, 0:2, :])
        assert torch.equal(x1.grad, grad[:, 2:4, :])
        assert torch.equal(x2.grad, grad[:, 4:6, :])


class TestChunkLayerPlan:
    """计划对象：SP 关闭时默认 contiguous、冻结不可变"""

    def test_default_sequence_partition_is_contiguous(self):
        plan = ChunkLayerPlan(
            original_cu_seqlens=None,
            layout="bsnd",
            batch_size=1,
            sequence_length=8,
            num_chunks=2,
            cache_key="k",
            forward_id=0,
            chunk_infos=(),
        )
        assert plan.sequence_partition == SequencePartition()
        assert plan.sequence_partition.mode == "contiguous"

    def test_plan_is_frozen(self):
        plan = ChunkLayerPlan(
            original_cu_seqlens=None,
            layout="bsnd",
            batch_size=1,
            sequence_length=8,
            num_chunks=2,
            cache_key="k",
            forward_id=0,
            chunk_infos=(),
        )
        with pytest.raises(Exception):
            plan.sequence_length = 16


class TestSchedulerGuards:
    """调度器在触碰设备/缓存前的入参校验（无需并行状态即可命中）"""

    def test_rejects_past_key_values(self):
        _, scheduler = _make_scheduler()
        with pytest.raises(ValueError, match="cannot use past_key_values"):
            scheduler(torch.randn(1, 8, 2), (None, None), past_key_values=object())
