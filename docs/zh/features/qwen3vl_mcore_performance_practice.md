# Qwen3-VL-30B Megatron-Core LoRA 性能优化实践

## 1. 优化目标

本实践记录 Qwen3-VL-30B-A3B 图片 LoRA SFT 在 MindSpeed-MM Megatron-Core 后端上的资源配置、性能优化和稳定性结果。

优化目标是在四卡昇腾环境中完成稳定的 5000-step 训练，并缩短 warmup 后的单步耗时。

## 2. 实验配置与统计口径

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-VL-30B-A3B-Instruct |
| 设备 | 4×Ascend NPU |
| 并行拓扑 | `TP1-PP2-EP2` |
| 训练方式 | Q/K/V/O LoRA |
| LoRA 参数 | rank 64、alpha 128、dropout 0.05 |
| 序列长度 | 8192 |
| Micro batch | 1 |
| Global batch | 4 |
| Optimizer steps | 5000 |
| 训练精度 | BF16 |

速度对比来自参考实现和 MCore 的完整 5000-step 日志。两端使用相同四卡、GBS4、序列长度 8192、BF16、LoRA 参数和固定样本计划。

统计统一剔除前 100 个 warmup steps。参考实现的 step time 由相邻 `elapsed_ms` 记录计算，MCore 使用日志中的 per-iteration timing；两端均统计 steps 101–5000。

## 3. PP2 + EP2 的资源分配

Qwen3-VL-30B-A3B 同时包含视觉塔、48 层文本 Transformer 和 128 个 MoE 专家。单纯复制全部模块会造成单卡常驻量过高。

默认拓扑使用 PP2 分担文本层，使用 EP2 分担 MoE 专家，视觉塔位于第一个 PP stage。checkpoint 转换与训练使用相同拓扑。

该布局把语言层和专家权重拆到四张卡，同时保留 GBS4 和完整 8192 序列长度。

## 4. GroupedMLP 与 grouped GEMM

逐专家执行会产生大量 Python 调度和小算子。转换阶段将 EP-local 专家权重物化为 `GroupedMLP.weight1/weight2`，训练阶段启用 grouped GEMM。

训练配置使用本地 `GroupedMLP`，并启用 MoE permute fusion 与 all-to-all token dispatcher。

grouped GEMM 减少逐专家调度。转换阶段校验专家编号、fc1/fc2 权重配对和 tensor 形状。

## 5. Activation recompute 策略

变长图像输入使不同 batch 的视觉 token 数量差异较大，最重 PP stage 会出现更高的 activation 峰值。

最终配置对文本 Transformer 使用 full/block recompute，并将 `recompute_num_layers` 设置为 28，以覆盖最重 stage 的 activation 峰值。

DeepStack 视觉特征在 checkpointed forward 内部注入，使反向重计算与原始前向一致。

## 6. 冻结与融合配置

视觉塔、projector 和基础语言模型参数保持冻结，只更新 Q/K/V/O adapter。checkpoint 保存 LoRA 模型状态以及断点续训所需的 optimizer、scheduler 和随机状态。

训练配置同时启用 FlashAttention、fused RMSNorm、fused SwiGLU、distributed optimizer、variable sequence lengths 和 BF16。

TP2＋sequence parallel 回归中，为复制的 LoRA 矩阵设置 sequence-parallel 标记，使其梯度参与 TP 组汇总。

## 7. 5000-step 训练速度对比

剔除前 100 个 warmup steps 后，4900 个稳态点的结果如下：

| 指标 | 官方参考实现 | MCore | MCore 优势 |
| --- | ---: | ---: | ---: |
| 平均 step time | 27377.836 ms | 2046.112 ms | 13.38× |
| step time 中位数 | 27212.946 ms | 2051.300 ms | 13.27× |
| step time P95 | 29478.546 ms | 2128.110 ms | 13.85× |
| 吞吐 | 0.146104 samples/s | 1.954927 samples/s | 13.38× |

参考实现完成训练循环约需 38 小时 4 分钟，MCore 完成相同 5000 steps 约需 2 小时 52 分钟。

MCore 的平均值、中位数和 P95 接近，说明 warmup 后没有持续性的步时退化。完整训练未出现 skipped 或 NaN iteration。

速度对比体现了本次 Megatron 并行与算子配置的组合效果。

## 8. 稳定性与回归结果

默认 `TP1-PP2-EP2` 完成 5000-step 训练并保存 iteration 5000 checkpoint。最终 LoRA shard 和完整训练日志已归档。

`TP2-PP1-EP2` 回归完成 iterations 1–2、checkpoint 保存、从 iteration 2 恢复以及 iteration 3 训练，验证了 split-QKV LoRA 在 TP2 下的训练与恢复链路。

评审改动的远端单测覆盖 LoRA 初始化和合并、GroupedMLP 权重往返转换、训练入口及图像预处理。

## 9. 优化结论

本次优化通过 PP/EP 权重拆分、GroupedMLP、grouped GEMM、按最重 stage 配置 activation recompute，以及冻结基座参数，实现了四卡 Qwen3-VL-30B 图片 LoRA 的稳定长跑。

这些策略适用于具有大规模 MoE 文本骨干、变长视觉输入和独立 Q/K/V LoRA 的 MCore 多模态训练。其他模型复用时，应重新评估 PP layer layout、专家数量、视觉 token 分布和 recompute 层数。

## 10. 交付状态

- [x] 四卡 5000-step MCore 稳态长跑
- [x] warmup 后平均值、中位数、P95 和吞吐统计
- [x] 同配置参考实现与 MCore 训练速度对比
- [x] PP/EP、GroupedMLP、grouped GEMM 和 recompute 优化
- [x] TP2 split-QKV LoRA checkpoint 回归
- [x] 完整日志和最终 LoRA checkpoint 归档
