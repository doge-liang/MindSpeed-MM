# Chunk Layer（层内分块计算）

> Chunk Layer 针对**单个 decoder 层**的前向做序列切分：把一个层的整段序列前向拆成若干连续子块，在层内串行逐块计算，从而把单层的激活峰值降到约 `1/块数`。块间需要传递的 full-attention K/V 与 linear-attention（GDN）状态由可微缓存托管，经 [Swap Core](swap_core.md) 的 `chunk_layer` 租户在前后向之间换出/取回。相邻特性见 [Async Activation Offload](async_activation_offload.md) 与 [Act Stash](act_stash.md)。

## 适用后端

FSDP2（当前仅在 Qwen3.5 / `qwen3_5_moe` 模型上实现与验证，截至 2026-10）

## 背景与挑战

长序列训练时，单个 decoder 层的前向仍要一次性展开整段序列：注意力中间激活与 attention workspace 随序列长度增长，成为单层显存峰值的主要来源。即使开启重计算，一层内前向的瞬时占用依然很高，直接限制了可训练的序列长度。

## 解决方案

Chunk Layer 把一个被选中的 decoder 层前向按序列切成 `chunk_layer_chunks` 个连续子块，在层内串行逐块执行：

- **分块执行**：每块只处理约 `seq / chunks` 个 token，注意力中间激活与 workspace 峰值随之降到约 `1/chunks`；序列不能被整除时余数归最后一块。
- **跨块状态链**：块与块之间需要串接 full-attention 的 K/V 以及 linear-attention（GDN）的卷积/循环状态。这些 carry 由可微缓存（FACache / GDNCache）保存，并在**前向与反向之间恒定卸载**——经 Swap Core 的 `chunk_layer` 租户换出 HBM、反向按需取回，保证跨块梯度正确。
- **输出拼接**：各块输出经 `_ChunkOutputCopy` 写回同一个输出缓冲，分片互不重叠，避免为整段梯度额外复制。

Chunk Layer 降低的是**层内激活峰值**，属于"层内分块 + 跨块缓存卸载"，与 Act Stash（激活 offload）、Op Replay（算子重放）互补，可共享同一份 `swap_plan` 预算。

### 收益与代价

- **收益**：单层激活峰值 ≈ `1/chunks`，可用更小的 HBM 预算训练更长序列。
- **代价**：层内串行执行，attention kernel 的并行度随块数增加而下降，kernel 启动与跨块 carry 拷贝的开销占比上升。块数需结合目标序列长度实测吞吐与显存折中选取。

## 使用场景

- **该开**：长序列（如 ≥128k）下单层激活成为瓶颈，或希望在固定卡数下进一步拉长序列。
- **不必开**：短序列、激活压力小的场景；显存充足时开启只引入额外串行与拷贝开销。

## 使用方法

Chunk Layer 由模型参数 `chunk_layer_chunks > 1` 触发。开启时**必须与 Act Stash 组合**（激活卸载协议：`enable_activation_offload: true` 且 `activation_offload_plan.impl: "stash"`），并让 `apply_modules` 覆盖所有被选中的分块层。可基于 `examples/qwen3_5/` 下的配置追加以下字段。

最小配置示例：

```yaml
model:
  model_id: qwen3_5_moe
  chunk_layer_chunks: 32          # >1 开启；序列在层内被切成 32 块
  chunk_layer_types:              # 参与分块的 decoder 层类型
    - full_attention
    - linear_attention

features:
  enable_activation_offload: true
  activation_offload_plan:
    impl: stash                             # 必须为 stash（legacy 不支持）
    apply_modules:
      - model.language_model.layers.{*}     # 必须覆盖全部被选中的 chunk 层
  swap_plan:
    capacity_mb: 1024                       # 与其它租户共享的预算
```

### 参数说明

| 配置项 | 类型 | 默认值 | 含义与取值约束 |
| --- | --- | --- | --- |
| `model.chunk_layer_chunks` | int | 1 | 每个被选中 decoder 层内部串行执行的子块数；`1` 表示关闭。须 ≥1，且序列长度需满足切分约束。 |
| `model.chunk_layer_types` | List[str] | `["full_attention", "linear_attention"]` | 参与分块的 decoder 层类型，取值仅 `full_attention` / `linear_attention`。`full_attention` 层须暴露 `self_attn` 且为因果注意力。 |
| `features.enable_activation_offload` | bool | false | 开启 chunk_layer 时必须为 `true`。 |
| `features.activation_offload_plan.impl` | str | "legacy" | 必须为 `"stash"`；`legacy` 激活卸载不支持 chunk_layer。 |
| `features.activation_offload_plan.apply_modules` | List[str] | None | 必须非空，且覆盖全部被选中的 chunk 层模块。 |
| `features.swap_plan` | - | 见 [Swap Core](swap_core.md) | 全部租户共享的换入换出预算；chunk_layer 使用其中名为 `chunk_layer` 的缓存。 |

### 如何选 `chunk_layer_chunks`

- 峰值激活随块数下降，而层内串行度与跨块拷贝开销随块数上升；块数太少收益有限，太多则单块 kernel 过小、效率下降。
- 经验起点：让每块长度落在几百到几千 token（例如 128k 序列、块长约 4k → `chunks=32`），再按目标机型实测吞吐/显存取折中。

### 与序列并行（SP）组合

- **仅支持 Ulysses**：要求 `parallel.ulysses_parallel_size > 1`；开启 ring attention 时 chunk_layer 会直接报错。
- **chunk-major 分片**：每个全局块在 SP 各 rank 上各取一段连续子片，使调度器按本地块边界切片时恰好命中该 rank 的子片，从而与全局分块语义一致。
- **整除约束**：chunk-major 分片要求全局序列长度可被 `SP × chunks` 整除；启用 SP 时本地序列长度（`S / SP`）需可被 `chunks` 整除。
- **层类型约束**：启用 chunk-major 时，模型所有 decoder 注意力层类型都必须包含在 `chunk_layer_types` 中。

## 注意事项

### 已知约束

- **训练路径专用**：chunk_layer 不支持推理/生成（不能与 `past_key_values` / KV cache 组合）。
- **必须与 Act Stash 组合**：`enable_activation_offload: true` + `activation_offload_plan.impl: "stash"`，且 `apply_modules` 覆盖全部 chunk 层。
- **仅因果注意力**：`full_attention` 层要求 `self_attn.is_causal == True`。
- **Packed（TND）**：要求 `micro_batch_size=1`，且 `cu_seqlens` 末值等于全局序列长度。
- **整除**：SP 下本地序列长度需被 `chunks` 整除；chunk-major 下全局序列长度需被 `SP × chunks` 整除。
- **GDN 分块状态链**：`linear_attention` 的分块状态链需要 causal_conv1d 与 GDN final state；kvalgather 下未实现。
- **共享 swap 预算**：chunk_layer 与 Act Stash / Op Replay 共享 `swap_plan`，同时开启时按总换出量规划 `capacity_mb`。
