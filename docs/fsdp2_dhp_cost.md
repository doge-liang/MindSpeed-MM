# FSDP2 DHP 分卡耗时标定

训练入口从 `features.dhp.cost_profile_path` 读取 JSON。每个上下文并行度（CP）有一套以毫秒计的系数。在相同硬件拓扑、模型、精度、重算配置、视觉分卡方式和训练阶段下采集系数。八卡、四条样本且每条单独成组时，单组最大可以占五张卡。四条样本打包进同一组时，该组可以使用全部八张卡。校准需覆盖实际可选的 CP 度数。

## 输入与通信组预热

各 rank 的数据加载器提供相同的微批，包含 `input_ids`、`labels` 和微批内唯一的整数 `sample_ids`。右侧补齐时提供 `attention_mask`。视频微批另需提供按样本顺序拼接的 `pixel_values_videos` 和每条样本一行的 `video_grid_thw`。

路由器在主机上选出本卡需要的视频。每次优化器更新前，各 rank 统一核对所有微批的输入、标定系数和分组摘要。前 `warmup_steps` 个优化器步允许创建并缓存通信组，之后只能复用已缓存的组。预热数据需覆盖后续训练会用到的组。

## 在同一微批内打包

在现有 Qwen3-VL DHP 配置中设置 `features.dhp.sequence_packing: true`。默认值为 `false`，每条样本独占一组。两条路径都先从数据提供器取 `samples_per_step` 条样本，一个优化器步消费的全局样本数仍等于 `samples_per_step × gradient_accumulation_steps`。

开启后，规划器按序长递减，将短序列放入容量最合适的已有组，再为各组分卡。容量以 `tokens_per_rank` 为单位。多卡因果 Ring 为每条序列单独补齐到 `2 × CP` 的倍数，规划器在选择组宽时计入这些补齐位置。若补齐后现有分组无法分完全部 rank，规划器会尝试增加组数。所有样本合入一组时，它们共同使用整个上下文并行池。

路由器分别对每条样本移位标签，屏蔽段尾和补齐位置，再按段切分 token。Qwen 为每条样本独立生成位置编码。一个语言组内的样本共用一次模型前反向，注意力只访问同一段。视频微批沿用每条样本一个视频的输入格式，像素、网格和视觉特征按该组的样本顺序排列。固定视觉 CP 大于 1 时，每个原始样本仍有自己的视觉源组，反向按原样本归还梯度。

回归入口为 `bash tests/ut_fsdp/distributed/run_dhp_smokes.sh packing-cpu` 和 `bash tests/ut_fsdp/distributed/run_dhp_smokes.sh packing-npu`。CPU 用例逐样本对比 logits、监督位置、梯度与参数更新。NPU 用例覆盖分段因果注意力的前反向、跨样本隔离和视觉特征传输。

### 视觉特征分发

在已有训练配置中同时设置以下三项。数据提供器仍按原始视频顺序给出像素和网格。

```yaml
features:
  dhp:
    sequence_packing: true
    fixed_vision_cp: 1
    packed_vision_owners: true
```

当语言组全部为 CP1 时，每个 rank 将本地视频合并为一次视觉塔前向。存在多卡语言组时，以上配置启用 `ShardedVisionOwners`。它根据视频占位符和 zigzag 分片边界确定每行视觉特征的消费者，主 merger 和 DeepStack 通过一次 AllToAll 分发特征，反向沿相反方向传回梯度。各 rank 执行相同轮数的视觉计算，空闲轮次用梯度为零的填充输出保持 FSDP2 调用顺序一致。

`packed_vision_owners` 默认关闭。固定视觉 CP1 且关闭分发时，同一语言组的各 rank 分别批量编码本组视频。固定视觉 CP 大于 1 时，视觉源组执行空间 Ring，再向语言组传输特征。

## 评分

对当前组内各序列，令 $L_k$ 为未填充的语言输入 token 数，$\eta_k$ 为注意力掩码因素。用 $Q=\sum_k(1+\eta_k)L_k^2$ 和 $S=\sum_k L_k$ 分别计算二次项与线性项。每组只计一次固定开销。

| 分量 | 该 CP 度数下的估计 |
|---|---|
| 计算 $C$ | $a_1Q+a_2S+b_1$ |
| Ring 通信 $M$ | $a_3 S/v+b_2$，$v$ 是组内 P2P 带宽，单位 bytes/ms。CP1 的 Ring 通信为零。 |
| 计算与通信重叠 | 注意力计算和注意力通信分别用各自的系数拟合，取两者的较小值。外推时重叠量以对应的总计算和总通信时间为上限。 |
| 分卡依据 | 各组耗时为 $C+M-\text{重叠时间}$。动态规划选取最慢组预计耗时最短的布局。 |

纯文本使用因果掩码，$\eta=0$。Qwen3-VL 的语言序列使用因果注意力，视觉编码器在每个时间片内使用全注意力。论文没有给出混合样本的掩码换算公式。这里按新增可见 token 对数相对同形状全因果参考的比例计算。对语言长度 $L$、视觉网格 $(t,h,w)$ 和合并前单帧 patch 数 $s=hw$，取 $\eta=t s(s-1)/(L(L+1)+t s(s+1))$。采集和训练共用此函数。[DHP v1 §4.2–4.3](https://arxiv.org/html/2602.21788v1#S4.SS2)

分数对应一个组的前反向时间。数据载入、微批路由、整个全局批次的梯度累积和优化器更新要在端到端训练中单独计时。

## 从实测生成配置

下面的采集程序复用本项目 Qwen3-VL 的八卡基准环境。将 `JOB` 指向包含 `timing-tools/qwen_video.py`、`timing-tools/train-smoke.py` 和 `calibration-msrvtt/` 的工作目录，`MODEL` 指向已验证的 8B 权重，`OUTPUT` 指向新建的校准输出目录。下列行号对应独立 MSR-VTT 校准清单的三条样本。这是对指定度数的测量，一次采集不会选定将来训练的微批大小。

```bash
PYTHONPATH=. torchrun --standalone --nproc-per-node=8 scripts/profile_dhp_qwen.py \
    --benchmark-tools "$JOB/timing-tools" --pretrained "$MODEL" \
    --inputs "$JOB/calibration-msrvtt" --manifest "$JOB/calibration-msrvtt/manifest.json" \
    --output "$OUTPUT" --degrees 1 2 3 4 5 --indices 198 327 326 \
    --stage trainable --rules scripts/dhp_qwen_ascend_rules.json
python scripts/fit_dhp_cost_profile.py "$OUTPUT/observations.csv" "$OUTPUT/profile.json" \
    --scope "$OUTPUT/scope.json"
```

采集使用同一八卡 FSDP2 网格，默认固定视觉 CP1。按指定语言 CP 组预热，分别采集未开启 profiler 的前反向耗时与设备 trace，期间不更新权重。其他固定视觉并行度通过 `--vision-cp` 指定。长视频可通过 `--companion-index` 搭配能放进其他组的短视频。不同训练阶段分别标定。

采集器实测组内 P2P 带宽，从同一 rank 提取总计算、Ring 通信和注意力子项。附带的 Ascend 事件分类已在固定视觉 CP1 的 Qwen3-VL 上核验。改用视觉分卡、不同算子或不同拓扑时，可以给一个观测加 `--keep-traces`，用 `python scripts/extract_dhp_profile.py inspect trace_view.json` 核对通信归属和事件名称。若部分设备事件需要重新分类，保留的 trace 和 `retained.json` 可用于补提取。

拟合工具先用设备分项拟合各 CP 的非负系数。如果 CSV 包含 `unprofiled_forward_backward_ms`，再用拟合集上未开 profiler 的实测时间估计公式（8）已有的常数 $b_1$，其余系数保持原值。这个常数包含当前训练栈的固定开销。论文没有公开拟合代码，这里将具体标定方法与原公式分开记录。预留的独立视频只用于核对预测时间。

```yaml
features:
  dhp:
    enabled: true
    cost_profile_path: /path/to/profile.json
```

在已有 DHP 配置中加入文件路径，并保证每个 rank 读到同一份内容。训练入口首次处理微批时加载并缓存系数，核对卡数、输入模态、实际视觉 CP 度数及视觉塔冻结状态。遇到所需 CP 度数缺测时会报告具体度数。已有的纯规划器工具仍然可以用旧的注意力工作量公式回放历史实验。
