# Qwen3-VL-30B Megatron-Core LoRA 开发模型实践

## 1. 背景与交付范围

本实践将 Qwen3-VL-30B-A3B 官方图片 LoRA SFT 迁移到 MindSpeed-MM Megatron-Core 后端，并复用仓库通用的 `pretrain_vlm.py` 入口。

交付内容包括 30B 图片 SFT、Q/K/V/O 独立 LoRA、TP/PP/EP 并行训练、adapter checkpoint 保存与恢复，以及固定 global-batch 计划下的 5000-step 精度对齐。

## 2. 模型与训练配置

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-VL-30B-A3B-Instruct |
| 训练范围 | 图片 LoRA SFT |
| LoRA 目标 | Q、K、V、O |
| LoRA 参数 | rank 64、alpha 128、dropout 0.05 |
| 默认并行拓扑 | `TP1-PP2-EP2` |
| TP2 回归拓扑 | `TP2-PP1-EP2` |
| 序列长度 | 8192 |
| Micro batch | 1 |
| Global batch | 4 |
| Optimizer steps | 5000 |
| 数据 | Cambrian-737K 固定训练子集 |

视觉塔、projector 和基础语言模型保持冻结，只更新 Q/K/V/O adapter。

## 3. 官方图像处理与模板对齐

图像预处理对齐官方 processor 的 smart-resize、pixel values、grid 和图片占位符处理。

Qwen3-VL 子类将缩放交给 image processor。处理用户消息时，按图片占位符分段并去掉各文本片段首尾的空白；assistant 内容保持原样。

Qwen3-VL template 通过共享构造 helper 注册各变体，变体声明各自的差异配置。

## 4. fused QKV 上的独立 LoRA

官方 PEFT 为 Q、K、V、O 分别建立 adapter，而 Megatron 将 Q/K/V 合并到 `linear_qkv`。如果只对 fused tensor 使用一组 LoRA，就无法保持官方参数化方式。

迁移方案如下：

1. 为 Q、K、V 分别建立 A/B adapter。
2. 按 grouped-query attention 布局重排三路 LoRA delta。
3. 将重排后的 delta 写回 fused QKV 输出布局。
4. O adapter 继续作用于 `linear_proj`。

TP2 下，Q/K/V adapter 的 B 矩阵随输出维分片，A 矩阵保持复制。开启 sequence parallel 时，Megatron 在 TP 组内汇总复制矩阵的梯度：列并行同步 A，行并行同步 B。这也适用于普通 LoRA。

实现检查 TP size、query groups、adapter 数量和 adapter 名称。

## 5. MoE GroupedMLP checkpoint 转换

Qwen3-VL-30B-A3B 包含 128 个 MoE 专家。HF 权重转换后，需要先按 EP 切分本地专家，再转换成 Megatron `GroupedMLP` 使用的 `weight1` 和 `weight2`。

转换过程检查本地专家编号连续、fc1/fc2 成对、tensor 维数正确，以及 fc1 满足 SwiGLU 的 shape 关系。零匹配或专家不完整会直接失败。

开启 `moe_grouped_gemm` 时，训练加载转换后的 grouped checkpoint。

## 6. 非均匀 PP checkpoint 映射

Qwen3-VL 的 ViT、文本层和 DeepStack 可以使用非均匀 PP 布局。文本和视觉 Transformer 原本分别处理 checkpoint layer axis，容易出现重复和不一致。

迁移后，两者共用 `remap_layer_axis` helper，统一处理 `ShardedTensor`、`ShardedObject` 和 `ShardedTensorFactory` 的全局层轴。

兼容逻辑保留了没有 `pipeline_num_layers` 的模型行为，也兼容工厂对象缺少可选方法的旧版本。

## 7. DeepStack activation recompute

DeepStack 会把多层视觉特征注入对应文本层。若注入发生在 activation checkpoint 区域之外，反向重计算不能重建相同的前向路径。

修复后，DeepStack tensors 作为 checkpoint 输入传递，并在重计算区域内注入，使前向与反向重建路径一致。

## 8. 固定 batch 计划与精度验证

正式 YAML 使用仓库标准 `BaseRandomBatchSampler`。固定 global-batch 计划用于参考端和 MCore 端的精度对齐。

复现工具 `examples/qwen3vl/run_qwen3vl_mcore_fixed_plan.py` 从 JSONL 读取 GBS4 样本计划，并配置 dataloader 按计划重放。两端因此能够按完全相同的样本顺序训练。

官方参考端与 MCore 端都产生了完整的 step 1–5000 loss 序列。验收结果如下：

| 指标 | 结果 |
| --- | ---: |
| 50-step 分组平均相对误差 | 0.933539% |
| 全程平均 loss 相对误差 | 0.346073% |

证据包包括 50-step loss PNG、100 点分组 CSV 和两端完整训练日志。

## 9. 并行与 checkpoint 回归

默认 `TP1-PP2-EP2` 拓扑完成 5000-step 长跑，训练过程为 0 skipped、0 NaN，iteration 5000 checkpoint 保存成功。

split-QKV LoRA 使用 `TP2-PP1-EP2` 完成四卡回归：先运行 iterations 1–2 并保存 checkpoint，再从 iteration 2 恢复并完成 iteration 3。

恢复链路成功加载 optimizer、scheduler、随机状态和 LoRA shard。TP ranks 之间的复制 adapter 权重最大差值为 0。

在相同四卡、GBS4、序列长度 8192、BF16、LoRA 参数和固定样本计划下，MCore 还显著缩短了训练时间。

剔除前 100 个 warmup steps 后，参考实现平均步时为 27377.836 ms，MCore 为 2046.112 ms；吞吐从 0.146104 提升到 1.954927 samples/s，对应 13.38 倍提升。

参考实现完成 5000-step 训练循环约需 38 小时 4 分钟，MCore 约需 2 小时 52 分钟。该结果体现了 PP/EP 并行、GroupedMLP、融合算子和 activation recompute 配置的综合收益。

## 10. 使用与复现

转换 checkpoint：

```bash
HF_MODEL_DIR=ckpt/Qwen3-VL-30B-A3B-Instruct \
MM_CKPT_DIR=ckpt/Qwen3-VL-30B-A3B-Instruct-mcore-tp1-pp2-ep2 \
bash examples/qwen3vl/convert_qwen3vl_30B_mcore_lora.sh
```

启动默认四卡训练：

```bash
bash examples/qwen3vl/finetune_qwen3vl_30B_mcore_lora.sh
```

按固定计划重放训练：

```bash
python3 -m torch.distributed.run --nproc_per_node 4 \
  examples/qwen3vl/run_qwen3vl_mcore_fixed_plan.py \
  examples/qwen3vl/qwen3vl_mcore_lora_sft_30B.yaml \
  data/cambrian-737k/split/cambrian_train_plan_gbs4.jsonl
```

## 11. 交付结果

- [x] Qwen3-VL-30B MCore LoRA 配置和启动脚本
- [x] HF-to-MCore checkpoint 转换
- [x] 官方对齐的图像处理与模板
- [x] Q/K/V/O 独立 LoRA 和 TP2 分片
- [x] TP1/TP2、PP2、EP2 训练与 checkpoint 恢复
- [x] 5000-step 精度对齐
- [x] 自动化测试与四卡回归
