# Qwen3_VL 使用指南

<p align="left">
</p>

## 目录

- [版本说明](#版本说明)
  - [参考实现](#参考实现)
  - [变更记录](#变更记录)
- [环境安装](#环境安装)
  - [环境准备](#1-环境准备)
  - [环境搭建](#2-环境搭建)
- [权重下载及转换](#权重下载及转换)
  - [权重下载](#1-权重下载)
- [数据集准备及处理](#数据集准备及处理)
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)
  - [启动推理](#4-启动推理)
- [Megatron-Core LoRA 图片 SFT](#megatron-core-lora-图片-sft)
- [PMCC](#pmccprivacy-and-model-confidential-computing)
- [环境变量声明](#环境变量声明)

## 版本说明

### 参考实现

```shell
url=https://github.com/huggingface/transformers.git
commit_id=c0dbe09
```

### 变更记录

2025.09.28: 首次支持Qwen3-VL模型

---
<a id="jump1"></a>

## 环境安装

<a id="jump1.1"></a>

### 1. 环境准备

【模型开发时推荐使用配套的环境版本】

请参考[安装指南](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/zh/guides/installation/install_guide.md)，完成昇腾软件安装。

<a id="jump1.2"></a>

### 2. 环境搭建

⚠️如果您之前已经使用过MindSpeed-MM其他模型，这里强烈建议您切换至新的工作目录以及构建新的Conda环境，用以规避可能存在的部分第三方库版本不一致导致的风险。

拉取MindSpeed MM代码仓，并进入代码仓根目录：

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
bash scripts/install.sh --megatron --msid 96bc0a3bf3398bf45ac26e0bded95ee174ac449b && pip install -r examples/qwen3vl/requirements.txt
```

---

<a id="jump2"></a>

## 权重下载及转换

<a id="jump2.1"></a>

### 1. 权重下载

从Hugging Face库下载对应的模型权重:

> [!NOTE]
>
> 如无法顺利访问HuggingFace社区下载资源，推荐前往ModelScope下载，需关注待下载文件的正确性与安全性。

- 模型地址: [Qwen3-VL-*B](https://huggingface.co/collections/Qwen/qwen3-vl-68d2a7c1b8a8afce4ebd2dbe)；

 将下载的模型权重保存到本地的`ckpt/hf_path/Qwen3-VL-*B-Instruct`目录下。(*表示对应的尺寸)

如果使用fsdp2的meta init初始化模型，需要先完成以下权重转换

```bash
mm-convert Qwen3VLConverter hf_to_dcp \
  --hf_dir Qwen3-VL-xxB \
  --dcp_dir Qwen3-VL-xxB-dcp

# 转换后的目录结构为：
# ———— Qwen3-VL-xxB-dcp
#   |—— release
#   |—— latest_checkpointed_iteration.txt
```

并在examples/qwen3vl/qwen3vl_full_sft_xxB.yaml的`gpt_args`中设置`init_model_with_meta_device`为true，同时将该yaml中的`MM_MODEL_LOAD_PATH`修改为转换后的dcp权重路径（写到`release`文件夹的上一级目录，如`Qwen3-VL-xxB-dcp`）。

注意，针对Qwen3VL-30B和Qwen3VL-235B模型，必须使用meta init初始化加载权重，仓上默认开启init_model_with_meta_device。

---
<a id="jump3"></a>

## 数据集准备及处理

- 使用**真实数据集**训练：参考[针对VL模型的数据构造 · 使用真实数据集](../../docs/zh/features/data/building_data_for_VLModel.md#real-data)（下载COCO2017 → 下载LLaVA-Instruct-150K标注 → 运行转换脚本生成`mllm_format_llava_instruct_data.json`）。
- 使用**虚构数据**做功能/性能测试：参考[针对VL模型的数据构造 · 使用虚构数据](../../docs/zh/features/data/building_data_for_VLModel.md#mock-data)。

## 微调

<a id="jump4.1"></a>

### 1. 准备工作

配置脚本前需要完成前置准备工作，包括：**环境安装**、**权重下载及转换**、**数据集准备及处理**，详情可查看对应章节。

<a id="jump4.2"></a>

### 2. 配置参数

【模型类别配置】
当前默认微调nothink模型，如果想微调qwen3-VL-thinking模型，请将配置文件`qwen3vl_full_sft_xxB.yaml`中的`template`配置为`qwen3_vl`，
`enable_thinking`配置为`true`。

【数据目录配置】

根据实际情况修改`qwen3vl_full_sft_xxB.yaml`中的数据集路径，包括`model_name_or_path`、`dataset_dir`、`dataset`等字段。

示例：如果数据及其对应的json都在/home/user/data/目录下，其中json目录为/home/user/data/video_data_path.json，此时配置如下：
`dataset_dir`配置为/home/user/data/;
`dataset`配置为./data/video_data_path.json
注意此时`dataset`需要配置为相对路径

> **注意**：运行时会将`dataset_dir`与标注 JSON 中的媒体文件相对路径（如`./train2017/000000033471.jpg`）拼接，因此`dataset_dir`必须配置为**媒体文件实际所在目录的父目录**（如图片在`train2017/`下，`dataset_dir`应指向`train2017/`的父目录），否则会报`FileNotFoundError`找不到媒体文件。详见[VL模型数据准备](../../docs/zh/features/data/building_data_for_VLModel.md)。

以Qwen3VL-xxB为例，`qwen3vl_full_sft_xxB.yaml`进行以下修改，注意`model_name_or_path`的权重路径为转换前的权重路径,即原始hf权重路径。

**注意`cache_dir`在多机上不要配置同一个挂载目录避免写入同一个文件导致冲突**。

```yaml
HF_MODEL_LOAD_PATH: &HF_MODEL_LOAD_PATH ./ckpt/hf_path/Qwen3-VL-8B-Instruct
DATASET_PATH: &DATASET_PATH ./data/mllm_format_llava_instruct_data.json
data:
  dataset_param:
    dataset_type: huggingface
    preprocess_parameters:
      model_name_or_path: *HF_MODEL_LOAD_PATH

    basic_parameters:
      dataset_dir: ./data
      dataset: *DATASET_PATH
      cache_dir: ./data/cache_dir
```

如果需要加载大批量数据，可使用流式加载，修改`qwen3vl_full_sft_xxB.yaml`中的`sampler_type`字段，增加`streaming`字段。（注意：使用流式加载后当前仅支持`num_workers=0`，单进程处理数据，会有性能波动，并且不支持断点续训功能。）

```yaml
data:
  dataset_param:
    basic_parameters:
      streaming: true
  dataloader_param:
      sampler_type: stateful_distributed_sampler
```

【模块冻结配置】

当前支持vision encoder、vision projector、text decoder及lm head模块的冻结，其中，vision encoder、vision projector默认训练时为冻结状态，

通过配置`qwen3vl_full_sft_xxB.yaml`文件中`model`字段下各个模块的`freeze`字段，来修改各个模块的冻结与否。

【MoE 加速配置】

开启MoE融合可以提升模型训练性能，开启方式为将`qwen3vl_full_sft_xxB.yaml`文件中修改`use_npu_fused_moe`字段为`true`

注意：FusedMoE特性依赖较新版本，新版本的下载链接和安装方式参考[【环境准备】](#1-环境准备)章节。

【MoE 专家并行配置】

开启MOE专家并行可以有效降低内存峰值，当前开启专家并行时，需先设置MOE融合加速，即将`qwen3vl_full_sft_xxB.yaml`文件中修改`use_npu_fused_moe`字段为`true`。
专家并行开启方式在`fsdp2_config.yaml`文件中设置expert_parallel_size > 1，例如:

```yaml
expert_parallel_size: 16
```

注意：专家并行数需能够被模型专家数整除。

【序列并行配置】

当前已支持Ulysses序列并行，当使用长序列训练时，需要开启CP特性，开启方式为在`qwen3vl_full_sft_xxB.yaml`中设置context_parallel_size > 1，例如

```yaml
gpt_args:
  context_parallel_size: 4
```

【Attention配置】

- 是否计算AttnMask
  配置方式为在 `qwen3vl_full_sft_xxB.yaml` 文件中修改`is_causal`字段。
  是否使用causal_mask，设置为 true 时按照causal mask计算，为 false 时会创建完整的attention mask，长序列时推荐使能以节省显存。

- attn_implementation 和 layout配置
  当前支持vision和text模块选择不同的Attntion实现方式，具体为在`qwen3vl_full_sft_xxB.yaml`文件中修改`attn_implementation`字段，当前支持情况如下表。

  | 模块| 支持的FA以及layout | 支持的cp类型 |
  | --- | --- | --- |
  | ViT | `flash_attention_2`: `TND` | ulysses、ring、usp |
  | ViT | `flash_attention_2`: ``BNSD`` | ulysses |
  | ViT | `sdpa`: ``BNSD`` | ulysses |
  | LLM | `flash_attention_2`: `TND` | ulysses、ring、usp |
  | LLM | `flash_attention_2`: `BNSD` | ulysses、ring、usp |
  | LLM | `flash_attention_2`: `BSND` | ulysses |
  | LLM | `sdpa`: `BNSD` | ulysses |

【synchronize_per_layer配置】
当使用FSDP2训练时，可能会存在显存未及时释放导致OOM的问题，可以开启`synchronize_per_layer`让每个transformer layer强制同步，缓解多流复用带来显存未及时释放问题，降低部分显存使用。
开启方式为在 `qwen3vl_full_sft_xxB.yaml` 文件中修改`synchronize_per_layer`字段，当前已默认设置为true

【activation_offload配置】
使用activation_offload可以将重计算过程中产生的checkpoint点的激活值移动到host，反向异步从host传输到device，降低device激活显存占用，配置方式为在`qwen3vl_full_sft_xxB.yaml`中将`activation_offload`字段设置为True。

【FSDP2 offload_to_cpu配置】
在fsdp2_config.yaml配置offload_to_cpu为True, 可以将参数，梯度和优化器状态卸载到CPU内存，进一步降低显存。但同时训练速度相对会变慢，在显存足够的情况下不建议开启。
功能描述请详见：docs/zh/features/parallel/fsdp2.md。
开启该功能时，同时需要在`qwen3vl_full_sft_xxB.yaml`文件中`gpt_args`配置项里配置`distributed_backend: npu:hccl,cpu:gloo`，以开启双通信后端。

【chunkloss 配置】
参考[chunk loss文档](../../docs/zh/features/optimization/chunkloss.md)

【负载均衡损失配置】
支持自定义moe模型中专家负载均衡的aux_loss的系数，在`qwen3vl_full_sft_xxB.yaml`中的`router_aux_loss_coef`，默认为0.0，即不计算该损失。

【模型保存加载及日志信息配置】

根据实际情况配置`qwen3vl_full_sft_xxB.yaml`的参数，包括加载、保存路径以及保存间隔`save_interval`（注意：分布式优化器保存文件较大耗时较长，请谨慎设置保存间隔）

```yaml
# 转换后的dcp权重或断点续训权重加载路径
MM_MODEL_LOAD_PATH: &MM_MODEL_LOAD_PATH ./ckpt/save_dir/Qwen3-VL-xxB-Instruct
SAVE_PATH: &SAVE_PATH save_dir
gpt_args:
  ## training:
  no_load_optim: true  # 不加载优化器状态，若需加载请移除
  no_load_rng: true  # 不加载随机数状态，若需加载请移除
  no_save_optim: true  # 不保存优化器状态，若需保存请移除
  no_save_rng: true  # 不保存随机数状态，若需保存请移除

  ## save_and_logging:
  log_interval: 1  # 日志间隔
  save_interval: 10000   # 保存间隔
  save: *SAVE_PATH  # 保存路径
```

根据实际情况配置`qwen3vl_full_sft_xxB.yaml`中的`init_from_hf_path`参数，该参数表示初始权重的加载路径。
根据实际情况配置`qwen3vl_full_sft_xxB.yaml`中的`image_encoder.vision_encoder.freeze`、`image_encoder.vision_projector.freeze`、`text_decoder.freeze`参数，该参数分别代表是否冻结vision model模块、projector模块、及language model模块。
注：当前`qwen3vl_full_sft_xxB.yaml`中的各网络层数均为未过校验的无效配置，如需减层请修改原始hf路径下相关配置文件。

【单机运行配置】

配置`examples/qwen3vl/finetune_qwen3vl_xxB.sh`参数如下

```shell
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=29501
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))
```

【LoRA微调（可选）】

LoRA为框架通用能力，当前已支持30B模型的语言模块LoRA微调，参数介绍请参考[LoRA特性文档](../../docs/zh/features/training_mode/lora_finetune.md)。

LoRA微调场景下，需要先对原始权重完成以下权重转换

```bash
mm-convert Qwen3VLConverter hf_to_dcp \
  --hf_dir Qwen3-VL-30B-A3B-Instruct \
  --dcp_dir Qwen3-VL-30B-A3B-Instruct-dcp \
  --is_lora_base true

# 转换后的目录结构为：
# ———— Qwen3-VL-30B-A3B-Instruct-dcp
#   |—— release
#   |—— latest_checkpointed_iteration.txt
```

若需加载LoRA预训练权重，需要先对LoRA权重完成以下权重转换

```bash
mm-convert Qwen3VLConverter lora_hf_to_dcp \
  --hf_dir Qwen3-VL-30B-A3B-Instruct-lora \
  --dcp_dir Qwen3-VL-30B-A3B-Instruct-lora-dcp

# 转换后的目录结构为：
# ———— Qwen3-VL-30B-A3B-Instruct-lora-dcp
#   |—— release
#   |—— latest_checkpointed_iteration.txt
```

并在`examples/qwen3vl/qwen3vl_lora_sft_30B.yaml`中添加LoRA预训练权重路径，相关配置修改如下：

```shell
MM_MODEL_LOAD_PATH: &MM_MODEL_LOAD_PATH ./ckpt/mm_path/Qwen3-VL-30B-A3B-Instruct
LORA_MODEL_LOAD_PATH: &LORA_MODEL_LOAD_PATH ./ckpt/mm_path/Qwen3-VL-30B-A3B-Instruct-lora

...
# 原始的 load: *MM_MODEL_LOAD_PATH 需替换为 load_base_model: *MM_MODEL_LOAD_PATH
load: *LORA_MODEL_LOAD_PATH
load_base_model: *MM_MODEL_LOAD_PATH
...
```

运行以下命令进行LoRA微调

```shell
bash examples/qwen3vl/finetune_lora_qwen3vl_30B.sh
```

<a id="jump4.3"></a>

### 3. 启动微调

以Qwen3VL-xxB为例，启动微调训练任务。
loss计算方式差异会对训练效果造成不同的影响，在启动训练任务之前，请查看关于loss计算的文档，选择合适的loss计算方式[vlm_model_loss_calculate_type.md](../../docs/zh/features/optimization/vlm_model_loss_calculate_type.md)
通过修改`qwen3vl_full_sft_xxB.yaml`文件中的`loss_type`字段可以在不同的loss计算方式中切换。

```shell
bash examples/qwen3vl/finetune_qwen3vl_xxB.sh
```

**优化特性：**

- ChunkLoss：可以参考文档[ChunkLoss](../../docs/zh/features/optimization/chunkloss.md)开启该特性优化长序列时的显存占用。

---

<a id="jump4.4"></a>

### 4. 启动推理

训练完成之后，以Qwen3VL-xxB为例，将保存在`save_dir`目录下的权重转换成huggingface格式

```shell
mm-convert Qwen3VLConverter dcp_to_hf \
  --load_dir save_dir/iter_000xx/ \
  --save_dir save_dir/iter_000xx_hf/ \
  --model_assets_dir ./ckpt/Qwen3-VL-xxB-Instruct \
  --to_bf16 False \
```

其中，`iter_000xx`表示保存的第xx步的权重，`--save_dir`表示转换后的权重保存路径，`--model_assets_dir`原始huggingface权重的路径，`--to_bf16`表示权重数据类型是否从fp32转换成bf16。

完成权重转换之后，即可参考如下教程使用transformers库进行推理。

```shell
本脚本只为提供方便的推理工具以测试训练效果，不保证推理性能
使用教程：
1、按照用户自己的路径配置好MODEL_PATH、MODEL_TYPE和DATA_JSON_PATH
2、cd 切换到MindSpeed-MM路径下
3、source 用户的cann路径
4、必须通过export ASCEND_RT_VISIBLE_DEVICES手动指定使用哪些卡，否则执行时会遇到无法自动识别多张卡导致OOM的情况
5、执行python examples/qwen3vl/inference_demo.py
```

【多机运行配置】

如需拉起多机训练，修改启动脚本下 MASTER_ADDR、NODE_ADDR、NNODES以及NODE_RANK变量

``` shell
MASTER_ADDR: 主节点IP地址
NODE_ADDR: 本机IP地址
NODE_RANK: 第几个节点
NNODES: 一共几个节点
```

---

<a id="jump5"></a>

## Megatron-Core LoRA 图片 SFT

本示例实现官方 `sft_30a3b_lora.sh` 对应的 30B 图像 LoRA SFT。默认 Megatron-Core 配置使用 4 卡 `TP1-PP2-EP2`，通过 `pretrain_vlm.py CONFIG.yaml` 启动。训练行为参考 [Qwen3-VL 官方 finetune 实现](https://github.com/QwenLM/Qwen3-VL/tree/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-finetune)。

为对齐官方 LoRA，该配置在语言注意力的融合输入投影 `linear_qkv` 内分别建立独立的 q、k、v adapter，并在输出投影 `linear_proj` 上建立 o adapter；四路均使用 rank 64、alpha 128、dropout 0.05。最大序列长度为 8192，micro batch 为 1，默认在 4 卡上以 `TP1-PP2-EP2`、global batch 4 训练 5000 步。视觉塔、projector 和基础模型参数保持冻结。独立 q/k/v adapter 支持 TP1 和 TP2；基础权重转换、训练和断点续训必须使用同一拓扑。

先按实际环境修改 YAML 中的 Hugging Face processor、数据、基础 MCore checkpoint 和输出路径，再执行转换和训练：

```bash
HF_MODEL_DIR=ckpt/Qwen3-VL-30B-A3B-Instruct \
MM_CKPT_DIR=ckpt/Qwen3-VL-30B-A3B-Instruct-mcore-tp1-pp2-ep2 \
bash examples/qwen3vl/convert_qwen3vl_30B_mcore_lora.sh

bash examples/qwen3vl/finetune_qwen3vl_30B_mcore_lora.sh
```

30B 配置启用了 `moe_grouped_gemm`，转换脚本会把逐专家权重物化为与 Megatron `GroupedMLP` 一致的 `weight1`/`weight2`，训练时加载对应的 grouped checkpoint。
训练后，可用 `python3 -m checkpoint.common.merge_base_lora_weight` 将 adapter 合并到基座。传入基座、adapter 和输出目录，沿用训练的 TP/PP/EP 拓扑，并设置 `--lora_target_modules linear_qkv linear_proj --lora_r 64 --lora_alpha 128`。split-QKV 合并从基座目录的 `config.json` 读取 query group 数。基座转换时会保留原始配置，已有基座可从对应的 HF 模型目录补拷 `config.json`。合并后的 checkpoint 可通过 `mm-convert Qwen3VLMegatronConverter mm_to_hf` 导出，转换时会从 GroupedMLP 权重恢复各专家。

合并工具以 `weights_only=True` 读取基座和 adapter。合并训练态 adapter 前，在原训练环境中将自己训练、来源可信的 checkpoint 导出为纯权重，再把 `--lora_save_dir` 指向导出目录：

```bash
python3 examples/qwen3vl/export_lora_weights.py \
  outputs/qwen3vl-30b-mcore-lora/iter_0005000 \
  outputs/qwen3vl-30b-lora-weights
```

正式 YAML 使用 `BaseRandomBatchSampler`，默认关闭确定性模式。复现精度与性能报告时，在 `gpt_args` 中添加 `use_deter_comp: true`（初始化时会开启 `HCCL_DETERMINISTIC` 和 `CLOSE_MATMUL_K_SHIFT`），再按固定 global-batch 计划启动：

```bash
python3 -m torch.distributed.run --nproc_per_node 4 \
  examples/qwen3vl/run_qwen3vl_mcore_fixed_plan.py \
  examples/qwen3vl/qwen3vl_mcore_lora_sft_30B.yaml \
  data/cambrian-737k/split/cambrian_train_plan_gbs4.jsonl
```

启动脚本默认单机四卡，已验证 `TP1-PP2-EP2`、`TP2-PP1-EP2` 和 `TP2-PP2-EP1`。可通过 `NPUS_PER_NODE`、`NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT` 覆盖启动参数；修改设备规模时需同步调整 YAML 中的并行拓扑和 batch 配置。

## PMCC（Privacy and Model Confidential Computing）

PMCC是昇腾提供的一种隐私计算解决方案，用于保护模型训练过程中的模型权重和数据隐私。在微调Qwen3VL-32B模型时，若需要开启PMCC功能，首先需要在昇腾AI软件栈中安装PMCC组件。

```python
pip install ai_asset_obfuscate
pip install opencv-python
pip install pandas==2.3.3
```

启动pmcc权重加密和数据预处理加密处理，命令如下：

```bash
# 加密hf模型权重
python mindspeed_mm/tools/pmcc/pmcc_qwen3vl.py \
    --obf-type model \
    --hf-model-path "/data/ckpt/Qwen3-VL-32B-Instruct/" \
    --obf-seed "22222222222222222222222222222222" \
    --model-save-path "/data/pmcc/obf_hf_ckpt/" \
    --device-id 0 1 2 3 4 5 6 7

# 加密数据集
python mindspeed_mm/tools/pmcc/pmcc_qwen3vl.py \
    --obf-type data \
    --hf-model-path "/data/ckpt/Qwen3-VL-32B-Instruct/" \
    --obf-seed "22222222222222222222222222222222" \
    --src-json-path "/data/dataset/llava_instruct_150k.json" \
    --src-img-dir "/data/dataset/COCO2017/train2017" \
    --obf-json-path "/data/pmcc/obf_json_2000.json" \
    --obf-img-dir "/data/pmcc/obf_images" \
    --data-limit 2000

# 转换加密后的hf模型权重为dcp格式
mm-convert Qwen3VLConverter hf_to_dcp \
    --hf_dir /data/pmcc/obf_hf_ckpt \
    --dcp_dir /data/pmcc/obf_dcp_ckpt
```

完成模型和数据加密，加密HF权重转DCP格式后，修改`qwen3vl_full_sft_32B.yaml`文件中的`HF_MODEL_LOAD_PATH`、`MM_MODEL_LOAD_PATH`、`DATASET_PATH`、`DATASET_DIR`分别为加密后的HF权重路径、DCP权重路径、加密后的数据集json路径、数据集文件夹路径，修改`use_pmcc_data`参数为true，以开启PMCC数据加载。

---

<a id="jump10"></a>

## 环境变量声明

| 环境变量                      | 描述                                                                 | 取值说明                                                                                         |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `ASCEND_SLOG_PRINT_TO_STDOUT` | 是否开启日志打印                                                           | `0`: 关闭日志打屏<br>`1`: 开启日志打屏                                                                   |
| `ASCEND_GLOBAL_LOG_LEVEL`     | 设置应用类日志的日志级别及各模块日志级别，仅支持调试日志                             | `0`: 对应DEBUG级别<br>`1`: 对应INFO级别<br>`2`: 对应WARNING级别<br>`3`: 对应ERROR级别<br>`4`: 对应NULL级别，不输出日志 |
| `TASK_QUEUE_ENABLE`           | 用于控制开启task_queue算子下发队列优化的等级                                    | `0`: 关闭<br>`1`: 开启Level 1优化<br>`2`: 开启Level 2优化                                              |
| `COMBINED_ENABLE`             | 设置combined标志。设置为0表示关闭此功能；设置为1表示开启，用于优化非连续两个算子组合类场景 | `0`: 关闭<br>`1`: 开启                                                                           |
| `CPU_AFFINITY_CONF`           | 控制CPU端算子任务的处理器亲和性，即设定任务绑核                                    | 设置`0`或未设置: 表示不启用绑核功能<br>`1`: 表示开启粗粒度绑核<br>`2`: 表示开启细粒度绑核                                     |
| `HCCL_CONNECT_TIMEOUT`        | 用于限制不同设备之间socket建链过程的超时等待时间                                  | 需要配置为整数，取值范围`[120,7200]`，默认值为`120`，单位`s`                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | 控制缓存分配器行为                                                          | `expandable_segments:<value>`: 使能内存池扩展段功能，即虚拟内存特征                                            |
| `HCCL_EXEC_TIMEOUT`           | 控制设备间执行时同步等待的时间，在该配置时间内各设备进程等待其他设备执行通信同步         | 需要配置为整数，取值范围`[68,17340]`，默认值为`1800`，单位`s`                                                    |
| `ACLNN_CACHE_LIMIT`           | 配置单算子执行API在Host侧缓存的算子信息条目个数                                  | 需要配置为整数，取值范围`[1, 10,000,000]`，默认值为`10000`                                                    |
| `TOKENIZERS_PARALLELISM`      | 用于控制Hugging Face的transformers库中的分词器（tokenizer）在多线程环境下的行为    | `False`: 禁用并行分词<br>`True`: 开启并行分词                                                            |
| `MULTI_STREAM_MEMORY_REUSE` | 配置多流内存复用策略 | `0`：关闭多流内存复用。<br>`1`：开启多流内存复用。通过 `eraseStream` 擦除已有的 `recordStream` 标记。该模式持有张量的弱引用，不会延长张量的生命周期。<br>`2`：开启多流内存复用。跳过 `recordStream` 标记。该模式持有张量的强引用，可能延长张量的生命周期。<br>`3`：在模式 `1` 的基础上进一步优化内存复用，即使张量提前释放，也能擦除 `recordStream` 标记。 |
| `NPU_ASD_ENABLE`   | 控制是否开启TorchNPU的特征值检测功能 | 设置`0`或未设置: 关闭特征值检测<br>`1`: 表示开启特征值检测，只打印异常日志，不告警<br>`2`:开启特征值检测，并告警<br>`3`:开启特征值检测，并告警，同时会在device侧info级别日志中记录过程数据 |
| `ASCEND_LAUNCH_BLOCKING`   | 控制算子执行时是否启动同步模式 | `0`: 采用异步方式执行<br>`1`: 强制算子采用同步模式运行                                                               |
| `NPUS_PER_NODE`               | 配置一个计算节点上使用的NPU数量                                                  | 整数值（如 `1`, `8` 等）                                                                            |

---
