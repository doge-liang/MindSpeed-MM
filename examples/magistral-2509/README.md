# Magistral-Small-2509 FSDP2 训练说明

本示例使用纯 FSDP2 后端训练 Magistral-Small-2509。24B 模型的真实数据训练、检查点恢复、2000 步精度与性能对照及优化实验结果见[实践文档 issue](https://gitcode.com/Ascend/MindSpeed-MM/issues/703)。

## 安装与模型文件

按[安装指导](../../docs/zh/guides/installation/install_guide.md)准备环境。代表性 NPU 验证环境：

| 组件 | 版本 |
| --- | --- |
| 设备 | 单机 Atlas A2训练系列产品或 Atlas A3训练系列产品（8 卡）。 |
| CANN / 驱动 | 9.1.0 / 26.0.rc1。 |
| Python | 3.12.13。 |
| PyTorch / torch_npu | 2.10.0 / 2.10.0.post4。 |
| Transformers | 4.57.0。 |

安装后可按需核验基础依赖：

```bash
python -m pip install -e .
python - <<'PYCODE'
import torch, torch_npu, transformers, mindspeed.fsdp
print(torch.__version__, torch_npu.__version__, transformers.__version__)
PYCODE
```

从 [mistralai/Magistral-Small-2509](https://huggingface.co/mistralai/Magistral-Small-2509/tree/main) 下载 `config.json`、Hugging Face 格式的 safetensors 权重分片、索引和 `tekken.json`（本示例不使用 `consolidated.safetensors`）。

数据处理所需的 `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`chat_template.jinja`、`preprocessor_config.json` 和 `processor_config.json` 可从 [unsloth/Magistral-Small-2509](https://huggingface.co/unsloth/Magistral-Small-2509/tree/main) 获取并放入同一模型目录（保留官方权重与 `config.json`）。

训练前可校验配置与处理器加载：

```bash
python - <<'PYCODE'
from transformers import AutoConfig, AutoTokenizer, AutoProcessor
model_dir = '/home/data/Magistral-Small-2509'  # 修改为实际路径。
config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)
assert config.model_type == 'mistral3'
assert processor.patch_size * processor.spatial_merge_size == 28
print(type(tokenizer).__name__, type(processor).__name__)
PYCODE
```

## 数据与训练配置

按[图文数据构造指南](../../docs/zh/features/data/building_data_for_VLModel.md#real-data)准备 COCO 图像和 LLaVA 对话（包含 `images` 与 `messages`，每条样本的 `<image>` 占位符数量需与图像数量一致）。本示例覆盖文本与图像对话，未测试工具调用、视频或音频。

编辑 [主配置文件](magistral_2509_config.yaml)：

1. 设置 `data.dataset_param.preprocess_parameters.model_name_or_path`（`model.model_name_or_path` 和 `training.load` 通过 YAML 锚点复用该路径）。
2. 设置 `basic_parameters` 下的 `dataset_dir`、`dataset` 和 `cache_dir`；更换数据或预处理参数时使用新的缓存目录。
3. 按需要调整 `training.train_iters`、`training.save` 与 `save_interval`（默认不保存检查点，且 `no_save_optim`/`no_save_rng`/`no_load_optim`/`no_load_rng` 均为 `true`）。

默认配置采用 8 卡 BF16 纯 FSDP2 分片、激活重计算，冻结视觉编码器及多模态投影层；`micro_batch_size: 1`、`gradient_accumulation_steps: 1`（全局批大小 8）、`cutoff_len: 2048`、`lr: 1.0e-5`（cosine，warmup 0.1）；`fix_mistral_regex: true` 用于在 `transformers >= 4.57.3` 下修复 Mistral 分词空格正则（在 `4.57.0` 下会自动忽略）。

### 常用可选配置说明

本示例仅保留一份主配置文件，常见场景可按需修改对应字段：

| 场景 | 需调整的配置项 | 说明 |
| --- | --- | --- |
| **上下文并行（CP）** | `parallel.ulysses_parallel_size`、`parallel.ring_attention_size` | 开启 CP 时需同步按数据并行组数调整 `gradient_accumulation_steps` 以维持全局批大小。普通 `packing: true` 可配合 CP 使用（不提供跨样本注意力隔离）；当前 Flash Attention 与 CP 路径不支持 `neat_packing`、左侧 padding 或自定义 4D 掩码，会在前向入口显式报错。 |
| **ChunkLoss / 动态分块损失** | `features.enable_chunk_loss: true` 或 `features.enable_dynamic_chunk_loss: true`、`features.chunkloss_plan` | 避免物化完整词表 logits，降低显存峰值。 |
| **激活卸载** | `features.enable_activation_offload: true`、`features.activation_offload_plan` | 将指定语言层激活异步卸载至主机内存。 |
| **FSDP 预取与跨 Epoch 采样** | `parallel.fsdp_plan.num_to_forward_prefetch: 1`、`num_to_backward_prefetch: 1`、`data.dataloader_param.infinite_sampler: true` | 显式重叠 FSDP 通信与计算，并保持 worker 跨 epoch 持续预取。 |
| **4 卡显存受限场景** | 启动时设置环境变量 `NPUS_PER_NODE=4`，配置改 `training.gradient_accumulation_steps: 2`、`training.optimizer: adamw_swap` | 通过优化器状态换出降低单卡显存占用（需额外主机内存与传输带宽）。 |

## 启动

确认 8 张卡可用后，在仓库根目录运行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export NON_MEGATRON=true
bash examples/magistral-2509/finetune_magistral_2509.sh
```

脚本默认读取同目录 `magistral_2509_config.yaml`，也可通过第一个位置参数指定自定义配置文件路径；日志输出至 `logs/`。

## 单元测试

在具备完整依赖的环境中运行 CPU 回归测试：

```bash
NON_MEGATRON=true python -m pytest \
    tests/ut_fsdp/data/test_mistral3_pixtral.py \
    tests/ut_fsdp/models/mistral3/test_modeling_mistral3.py -q
```
