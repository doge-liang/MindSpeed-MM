import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
nn = torch.nn

MODULE_PATH = (
    Path(__file__).parents[5]
    / "mindspeed_mm/tasks/finetune/lora/split_qkv_lora.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("split_qkv_lora", MODULE_PATH)
split_qkv_lora = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(split_qkv_lora)

configure_split_qkv_lora = split_qkv_lora.configure_split_qkv_lora
mark_sequence_parallel_lora_weights = (
    split_qkv_lora.mark_sequence_parallel_lora_weights
)
split_qkv_lora_forward = split_qkv_lora.split_qkv_lora_forward


class FakeColumnParallelLinear(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        *,
        config=None,
        init_method=None,
        bias=False,
        gather_output=False,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.config = config
        self.gather_output = gather_output
        tensor_parallel_size = getattr(config, "tensor_model_parallel_size", 1)
        self.output_size_per_partition = output_size // tensor_parallel_size
        self.weight = nn.Parameter(
            torch.empty(self.output_size_per_partition, input_size)
        )
        if init_method is None:
            nn.init.zeros_(self.weight)
        else:
            init_method(self.weight)
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.output_size_per_partition))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias), None


class FakeLoraParallelLinear(nn.Module):
    def __init__(self, tensor_parallel_size=1, tensor_parallel_rank=0):
        super().__init__()
        self.parallel_config = SimpleNamespace(
            tensor_model_parallel_size=tensor_parallel_size,
            tensor_model_parallel_rank=tensor_parallel_rank,
        )
        self.base_layer = FakeColumnParallelLinear(
            2,
            8,
            config=self.parallel_config,
        )
        self.in_features = 2
        self.out_features = 8
        self.is_parallel_a = False
        self.disable_adapters = False
        self.merged = False
        self._active_adapter = "default"
        self.lora_A = nn.ModuleDict({"default": nn.Linear(2, 1, bias=False)})
        self.lora_B = nn.ModuleDict(
            {
                "default": FakeColumnParallelLinear(
                    1,
                    8,
                    config=self.parallel_config,
                )
            }
        )
        self.lora_dropout = nn.ModuleDict({"default": nn.Identity()})
        self.r = {"default": 1}
        self.lora_alpha = {"default": 1}
        self.scaling = {"default": 1.0}
        self.adapter_layer_names = ("lora_A", "lora_B")
        self.other_param_names = ("r", "lora_alpha", "scaling", "lora_dropout")

    @property
    def active_adapters(self):
        if isinstance(self._active_adapter, list):
            return self._active_adapter
        return [self._active_adapter]


@pytest.mark.parametrize(
    ("is_parallel_a", "replicated_adapter"),
    [(False, "lora_A"), (True, "lora_B")],
)
@pytest.mark.parametrize(("tp", "sp"), [(2, True), (2, False), (1, True)])
def test_mark_sequence_parallel_lora_weights_marks_only_replicated_sp_weight(
    is_parallel_a, replicated_adapter, tp, sp
):
    layer = FakeLoraParallelLinear(tensor_parallel_size=tp)
    layer.is_parallel_a = is_parallel_a
    if is_parallel_a:
        layer.lora_A, layer.lora_B = layer.lora_B, layer.lora_A
    sharded_weight = (layer.lora_A if is_parallel_a else layer.lora_B)["default"]
    sharded_weight.sequence_parallel = sp

    mark_sequence_parallel_lora_weights(layer)

    replicated_weight = getattr(layer, replicated_adapter)["default"].weight
    assert getattr(replicated_weight, "sequence_parallel", False) == (tp > 1 and sp)
    assert not hasattr(sharded_weight.weight, "sequence_parallel")


def test_split_qkv_lora_has_independent_q_k_v_adapters_and_forward_deltas():
    layer = FakeLoraParallelLinear()
    config = SimpleNamespace(
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=1,
        tensor_model_parallel_size=1,
    )
    configure_split_qkv_lora(layer, config, dropout=0.0)

    assert set(layer.lora_qkv_A["default"].keys()) == {"q", "k", "v"}
    assert set(layer.lora_qkv_B["default"].keys()) == {"q", "k", "v"}
    assert "default" not in layer.lora_A
    assert "default" not in layer.lora_B
    assert "lora_qkv_A" in layer.adapter_layer_names
    assert "lora_qkv_B" in layer.adapter_layer_names
    assert "lora_qkv_dropout" in layer.other_param_names
    assert "lora_qkv_scaling" in layer.other_param_names
    state_keys = set(layer.state_dict())
    assert "lora_qkv_A.default.q.weight" in state_keys
    assert "lora_qkv_B.default.v.weight" in state_keys
    assert not any(key.startswith("lora_A.default") for key in state_keys)
    assert not any(key.startswith("lora_B.default") for key in state_keys)

    with torch.no_grad():
        for projection in ("q", "k", "v"):
            layer.lora_qkv_A["default"][projection].weight.fill_(1.0)
        layer.lora_qkv_B["default"]["q"].weight.copy_(
            torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        )
        layer.lora_qkv_B["default"]["k"].weight.copy_(
            torch.tensor([[5.0], [6.0]])
        )
        layer.lora_qkv_B["default"]["v"].weight.copy_(
            torch.tensor([[7.0], [8.0]])
        )

    actual, bias = split_qkv_lora_forward(layer, torch.tensor([[1.0, 2.0]]))

    assert bias is None
    torch.testing.assert_close(
        actual,
        torch.tensor([[3.0, 6.0, 15.0, 21.0, 9.0, 12.0, 18.0, 24.0]]),
    )


@pytest.mark.parametrize(
    ("tensor_parallel_rank", "q_weight", "k_weight", "v_weight", "expected"),
    [
        (0, [[1.0], [2.0]], [[5.0]], [[7.0]], [[3.0, 6.0, 15.0, 21.0]]),
        (1, [[3.0], [4.0]], [[6.0]], [[8.0]], [[9.0, 12.0, 18.0, 24.0]]),
    ],
)
def test_split_qkv_lora_uses_local_grouped_qkv_layout_for_tp2(
    tensor_parallel_rank,
    q_weight,
    k_weight,
    v_weight,
    expected,
):
    layer = FakeLoraParallelLinear(
        tensor_parallel_size=2,
        tensor_parallel_rank=tensor_parallel_rank,
    )
    config = SimpleNamespace(
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=1,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
    )
    configure_split_qkv_lora(layer, config, dropout=0.0)

    assert layer.lora_qkv_num_query_groups == 1
    assert layer.lora_qkv_A["default"]["q"].weight.sequence_parallel is True
    assert layer.lora_qkv_B["default"]["q"].output_size == 4
    assert layer.lora_qkv_B["default"]["q"].output_size_per_partition == 2
    assert layer.lora_qkv_B["default"]["k"].output_size == 2
    assert layer.lora_qkv_B["default"]["k"].output_size_per_partition == 1

    with torch.no_grad():
        for projection in ("q", "k", "v"):
            layer.lora_qkv_A["default"][projection].weight.fill_(1.0)
        layer.lora_qkv_B["default"]["q"].weight.copy_(torch.tensor(q_weight))
        layer.lora_qkv_B["default"]["k"].weight.copy_(torch.tensor(k_weight))
        layer.lora_qkv_B["default"]["v"].weight.copy_(torch.tensor(v_weight))

    actual, bias = split_qkv_lora_forward(layer, torch.tensor([[1.0, 2.0]]))

    assert bias is None
    torch.testing.assert_close(actual, torch.tensor(expected))
