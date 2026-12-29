# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file
import logging
import gc
from datetime import datetime

import torch

from mindspeed_mm.fsdp.utils.dtype import get_dtype
from mindspeed_mm.fsdp.distributed.fully_shard_parallel import pregather_fsdp_params
from mindspeed_mm.fsdp.distributed.data_parallel import configure_ddp_gradient_sync
from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.utils.utils import move_to_device, get_time, configure_hsdp_gradient_sync, tensor_to_dtensor, \
    report_memory
from mindspeed_mm.fsdp.data.data_utils.utils import build_iterations
from mindspeed_mm.fsdp.optimizer.clip_grad_norm import clip_grad_norm
from mindspeed_mm.fsdp.tools.profiler import profiler
from mindspeed_mm.fsdp.tools.memory_profiler import memory_profiler
from mindspeed_mm.fsdp.utils.token_counter import TokenCounter
from mindspeed_mm.fsdp.log.metrics import metrics
from mindspeed_mm.fsdp.loss.loss_func import build_loss_func
from mindspeed_mm.fsdp.params.argument import Arguments
from mindspeed_mm.fsdp.utils.lora_utils import load_state_dict
from mindspeed_mm.fsdp.data.dataloader.dataloader import Preloader
from mindspeed_mm.fsdp.utils.constants import MEMORY_REPORT_ITERATION
from mindspeed_mm.fsdp.train.training_context import TrainingStage, TrainingContext
from mindspeed_mm.utils.aux_loss import (
    average_global_aux_loss_for_logging,
    reset_global_aux_loss_tracker,
)
from mindspeed_mm.fsdp.log import print_rank
from mindspeed_mm.fsdp.utils.device import prime_cpu_affinity_binding

logger = logging.getLogger(__name__)


def _dhp_residency_modules(model, mode: str, adapter=None) -> tuple[torch.nn.Module, ...]:
    if mode == "none":
        return ()
    if mode == "vision":
        unwrapped = getattr(model, "module", model)
        root = (
            adapter.vision_module(unwrapped)
            if adapter is not None
            else getattr(getattr(unwrapped, "model", None), "visual", None)
        )
        if root is None:
            return ()
    elif mode == "all":
        root = model
    else:
        raise ValueError("DHP weight_residency must be none, vision, or all")
    return tuple(dict.fromkeys(
        module for module in root.modules()
        if hasattr(module, "set_reshard_after_forward") and hasattr(module, "set_reshard_after_backward")
    ))


def _set_reshard_flags(modules, *, after_forward: bool, after_backward: bool):
    for module in modules:
        for setter, value in ((module.set_reshard_after_forward, after_forward),
                              (module.set_reshard_after_backward, after_backward)):
            try:
                setter(value, recurse=False)
            except TypeError as exc:
                if not any(message in str(exc) for message in (
                    "unexpected keyword argument 'recurse'", "takes no keyword arguments",
                )):
                    raise
                setter(value)


class TrainEngine:
    """Training engine that manages the main training loop and operations."""

    def __init__(
        self,
        args: Arguments,
        train_dataloader,
        model,
        optimizer,
        scheduler,
        checkpointer=None,
        load_checkpointer=None,
        save_checkpointer=None,
        lora_weight_manager=None,
        val_dataloader=None,
        on_step_end=None,
        on_train_start=None,
        **kwargs,
    ):
        self.args = args

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = scheduler
        self.checkpointer = checkpointer
        self.load_checkpointer = load_checkpointer or checkpointer
        self.save_checkpointer = save_checkpointer or checkpointer
        if self.load_checkpointer is None or self.save_checkpointer is None:
            raise ValueError("Both load_checkpointer and save_checkpointer must be provided.")
        self.lora_weight_manager = lora_weight_manager
        self.on_train_start = on_train_start
        # Optional per-step boundary hook registered by the feature layer
        # (e.g. the swap cache iteration boundary); None when nothing registers.
        self.on_step_end = on_step_end

        # Training state tracking
        self.iteration, self.consumed_train_samples = 0, 0

        # Token counter for TensorBoard token statistics (no-op unless enabled).
        self.token_counter = TokenCounter()
        self.dhp_router = None
        if args.features.dhp.enabled:
            from mindspeed_mm.fsdp.distributed.context_parallel.dhp_adapter import resolve_dhp_adapter
            from mindspeed_mm.fsdp.train.dhp_text import DHPTextRouter

            ps = get_parallel_state()
            world_size = torch.distributed.get_world_size()
            if (
                world_size < 2
                or ps.fully_shard_parallel_size != world_size
                or ps.get_dp_group_size() != world_size
                or ps.tensor_parallel_size != 1
                or ps.expert_parallel_size != 1
                or ps.is_cp_enable()
                or args.parallel.fsdp_plan.cpu_offload
            ):
                raise ValueError("DHP text training needs one fixed all-rank FSDP mesh and static CP, TP and EP of 1")
            unwrapped = getattr(self.model, "module", self.model)
            model_config = getattr(unwrapped, "config", None)
            model_id = getattr(args.model, "model_id", None)
            adapter = resolve_dhp_adapter(model_id, model_config)
            vision_trainable = adapter.detect_vision_trainable(unwrapped)
            self.dhp_router = DHPTextRouter(
                args.features.dhp,
                model_config,
                vision_trainable=vision_trainable,
                model_id=model_id,
                adapter=adapter,
            )

        # Load checkpoint if specified
        if args.training.load:
            self.iteration, self.consumed_train_samples = self.load()

        if args.training.lora.enable and args.training.lora.pretrained_lora_path:
            lora_state_dict = load_state_dict(args.training.lora.pretrained_lora_path)
            model_state_dict = model.state_dict()
            for key, value in lora_state_dict.items():
                if key in model_state_dict:
                    target_tensor = model_state_dict[key]
                    device_mesh = getattr(target_tensor, "device_mesh", None)
                    placements = getattr(target_tensor, "placements", None)
                    if device_mesh is not None and placements is not None:
                        target_tensor.copy_(tensor_to_dtensor(value, device_mesh, placements))
                    else:
                        target_tensor.copy_(value)
            print_rank(
                logger.info,
                f"Reloaded {len(lora_state_dict)} LoRA parameters from {args.training.lora.pretrained_lora_path}",
            )

    def average_losses_across_data_parallel_group(self, losses):
        """Reduce a tensor of losses across all GPUs."""
        ps = get_parallel_state()
        averaged_losses = torch.cat([loss.clone().detach().view(1) for loss in losses])
        torch.distributed.all_reduce(averaged_losses, group=ps.get_dp_group())
        averaged_losses = averaged_losses / torch.distributed.get_world_size(group=ps.get_dp_group())

        return averaged_losses

    def is_log_iteration(self, iteration: int) -> bool:

        interval = self.args.training.log_interval
        return interval > 0 and iteration % interval == 0

    def is_global_router_aux_loss_enabled(self) -> bool:
        loss_cfg = self.args.features.loss_cfg
        return (
            getattr(loss_cfg, "router_aux_loss_type", "local") == "global"
            and loss_cfg.router_aux_loss_coef > 0.0
        )

    def get_router_aux_loss_num_layers_for_logging(self) -> int:
        """Return the MoE layer count used by Megatron-style aux logging."""
        model = getattr(self.model, "module", self.model)
        config = getattr(model, "config", None)
        text_config = getattr(config, "text_config", None)
        num_layers = getattr(text_config, "num_hidden_layers", None)
        if num_layers is None:
            num_layers = getattr(config, "num_hidden_layers", None)
        return num_layers if isinstance(num_layers, int) and num_layers > 0 else 1

    def get_batch(self, data_iterator):
        """Generate a batch."""
        if data_iterator is not None:
            batch = next(data_iterator)
        else:
            raise ValueError("Data iterator is None. Unable to retrieve batch.")

        # Move input to device and cast precision
        if not self.args.data or not self.args.data.dataloader_param.enable_preload:
            param_dtype = self.args.parallel.fsdp_plan.param_dtype
            batch = move_to_device(batch, get_dtype(param_dtype) if param_dtype else None)
        return batch

    def set_loss_func(self, batch_data):
        args = self.args
        model = getattr(self.model, "module", self.model)
        is_raw = args.features.loss_cfg.loss_type == "raw"
        if is_raw and not (
            args.model.mtp_num_layers > 0
            and getattr(getattr(model, "mtp", None), "_ms_mm_mtp_adapter_created", False)
        ):
            # Native models retain their existing raw loss function and inputs.
            return
        plan = args.features.chunkloss_plan
        chunk_size = plan.chunk_size
        vocab_tile_size = plan.vocab_tile_size
        if args.features.enable_dynamic_chunk_loss:
            batch_data['total_chunk_size'] = plan.total_chunk_size
        if is_raw:
            # Only adapter-created MTP needs this auxiliary CE in raw mode.
            mtp_chunk = args.features.enable_chunk_loss or args.features.enable_dynamic_chunk_loss
            model.mtp_loss_function = build_loss_func(
                "default",
                chunk_size=chunk_size if mtp_chunk else None,
                vocab_tile_size=vocab_tile_size if mtp_chunk else None,
                is_mtp=True,
                **batch_data,
            )
            return
        loss_func = build_loss_func(args.features.loss_cfg.loss_type, chunk_size=chunk_size, vocab_tile_size=vocab_tile_size, **batch_data)

        model.loss_function = loss_func

        if getattr(args.model, "mtp_num_layers", 0) > 0:
            mtp_loss_func = build_loss_func(
                args.features.loss_cfg.loss_type,
                chunk_size=chunk_size,
                vocab_tile_size=vocab_tile_size,
                is_mtp=True,
                **batch_data,
            )
            model.mtp_loss_function = mtp_loss_func

        output_router_logits = args.features.loss_cfg.router_aux_loss_coef > 0.0
        if output_router_logits:
            batch_data.update(output_router_logits=True)

    def _dhp_text_step(self, train_dataloader_iter):
        accumulation_steps = self.args.training.gradient_accumulation_steps
        # Route the original host batch. H2D of every rank's entire replicated video pool
        # would defeat routing and keep all microbatches' device allocations live.
        microbatches = self.dhp_router.prepare_step(lambda: next(train_dataloader_iter), accumulation_steps)
        # Each routed count already includes every unique target in its replicated logical pool.
        valid_tokens = sum(batch.valid_tokens for batch in microbatches)
        global_loss_sum = None
        global_aux_loss_sum = None
        residency_mode = getattr(self.dhp_router, "weight_residency", "none")
        residency_modules = _dhp_residency_modules(self.model, residency_mode, self.dhp_router.adapter)
        completed = False
        try:
            microbatch_count = len(microbatches)
            for index, prepared in enumerate(microbatches):
                is_last = index == microbatch_count - 1
                configure_hsdp_gradient_sync(self.model, is_last)
                if residency_modules:
                    _set_reshard_flags(residency_modules, after_forward=False, after_backward=is_last)
                local_loss_sum, local_aux_loss = self._dhp_forward_backward(
                    prepared, valid_tokens, microbatch_count=microbatch_count
                )
                if global_loss_sum is None:
                    global_loss_sum = local_loss_sum.clone()
                else:
                    global_loss_sum.add_(local_loss_sum)
                if local_aux_loss is not None:
                    if global_aux_loss_sum is None:
                        global_aux_loss_sum = local_aux_loss.clone()
                    else:
                        global_aux_loss_sum.add_(local_aux_loss)
            completed = True
        finally:
            if residency_modules:
                try:
                    _set_reshard_flags(residency_modules, after_forward=True, after_backward=True)
                finally:
                    if not completed:
                        for module in residency_modules:
                            if hasattr(module, "reshard"):
                                module.reshard()

        torch.distributed.all_reduce(global_loss_sum, op=torch.distributed.ReduceOp.SUM)
        global_lm_loss = (global_loss_sum / valid_tokens).item()
        if global_aux_loss_sum is not None:
            torch.distributed.all_reduce(global_aux_loss_sum, op=torch.distributed.ReduceOp.SUM)
            avg_aux_loss = (global_aux_loss_sum / self.dhp_router.world_size).item()
            aux_coef = self.args.features.loss_cfg.router_aux_loss_coef
            global_total_loss = global_lm_loss + aux_coef * avg_aux_loss
            return {
                "loss": global_total_loss,
                "total loss": global_total_loss,
                "lm loss": global_lm_loss,
                "aux loss": avg_aux_loss,
            }
        return {"loss": global_lm_loss, "total loss": global_lm_loss}

    def _dhp_forward_backward(self, prepared, valid_tokens, *, microbatch_count: int = 1):
        from mindspeed_mm.fsdp.distributed.context_parallel.dhp_model_utils import call_dhp_model

        inputs = {"input_ids": prepared.input_ids}
        use_sparse_lm_head = (getattr(self.dhp_router, "sparse_lm_head", False)
                              and not getattr(self.model, "enable_chunk_loss", False))
        labels = prepared.local_labels.flatten()
        if use_sparse_lm_head:
            valid = (labels != -100).nonzero().flatten()
            # Visit lm_head in both passes even when this rank has no targets.
            inputs["logits_to_keep"] = valid if valid.numel() else labels.new_zeros((1,))
            if valid.numel():
                inputs["labels"] = labels.index_select(0, valid)
        else:
            inputs["labels"] = labels
        if prepared.pixel_values_videos is not None:
            inputs.update(pixel_values_videos=prepared.pixel_values_videos, video_grid_thw=prepared.video_grid_thw)
        non_tensor_modality = {}
        if getattr(prepared, "modality_inputs", None):
            for key, value in prepared.modality_inputs.items():
                if isinstance(value, torch.Tensor):
                    inputs[key] = value
                else:
                    non_tensor_modality[key] = value
        if prepared.attention_mask is not None:
            inputs["attention_mask"] = prepared.attention_mask
            inputs["dhp_validated_attention_mask"] = True
        if prepared.position_ids is not None:
            inputs["position_ids"] = prepared.position_ids
        if prepared.visual_positions is not None:
            inputs["dhp_visual_positions"] = prepared.visual_positions
        if prepared.source_grid is not None:
            inputs["dhp_source_grid_thw"] = prepared.source_grid
        param_dtype = self.args.parallel.fsdp_plan.param_dtype
        float_dtype = get_dtype(param_dtype) if param_dtype else None
        inputs = move_to_device(inputs, float_dtype)
        if non_tensor_modality:
            inputs.update(non_tensor_modality)
        if prepared.video_grid_tuples is not None:
            inputs["dhp_video_grid_tuples"] = prepared.video_grid_tuples
        if prepared.source_grid_tuples is not None:
            inputs["dhp_source_grid_tuples"] = prepared.source_grid_tuples
        if prepared.segment_lengths is not None:
            inputs["dhp_segment_lengths"] = prepared.segment_lengths
        if prepared.vision_transfer is not None:
            inputs["dhp_vision_transfer"] = prepared.vision_transfer
        if prepared.vision_owners is not None:
            inputs["dhp_vision_owners"] = prepared.vision_owners
        if prepared.replicated_vision:
            inputs["dhp_replicated_vision"] = True
        aux_coef = getattr(getattr(self.args.features, "loss_cfg", None), "router_aux_loss_coef", 0.0)
        if aux_coef > 0.0:
            inputs["output_router_logits"] = True
        labels = inputs.pop("labels", None)
        TrainingContext().set_training_stage(TrainingStage.FORWARD)
        output = call_dhp_model(self.model, inputs, prepared.context)
        inputs.pop("pixel_values", None)
        inputs.pop("pixel_values_videos", None)
        if labels is None:
            loss_sum = output.logits.float().sum() * 0.0
        else:
            logits = output.logits.float().flatten(0, -2)
            loss_sum = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")
        # FSDP averages gradients across the fixed world mesh; the denominator covers the whole step.
        loss = loss_sum * (self.dhp_router.world_size / valid_tokens)
        local_aux_loss = None
        if aux_coef > 0.0:
            aux_loss = getattr(output, "aux_loss", None)
            if isinstance(aux_loss, torch.Tensor):
                loss = loss + (aux_coef / microbatch_count) * aux_loss
                local_aux_loss = aux_loss.detach().float() / microbatch_count
        TrainingContext().set_training_stage(TrainingStage.BACKWARD)
        loss.backward()

        return loss_sum.detach(), local_aux_loss

    def train_step(self, train_dataloader_iter):
        """Perform a single training step with gradient accumulation."""
        if self.dhp_router is not None:
            return self._dhp_text_step(train_dataloader_iter)
        args = self.args
        global_aux_loss_enabled = self.is_global_router_aux_loss_enabled()
        total_base_loss = 0
        total_loss = 0
        total_lm_loss = 0 if global_aux_loss_enabled else None
        total_aux_loss = None
        all_mtp_loss = None
        ps = get_parallel_state()
        # Reset the token counter for this step. Counts are only collected on the
        # steps that will be logged (the same condition the per-layer grad norms
        # below use), so a non-log step pays nothing at all; the counters are read
        # once per step in training_log.
        self.token_counter.reset(
            (args.tools.metrics.token_stats or args.tools.metrics.token_stats_per_rank)
            and self.is_log_iteration(self.iteration + 1)
        )
        if global_aux_loss_enabled:
            reset_global_aux_loss_tracker()
        # Gradient accumulation
        for step in range(args.training.gradient_accumulation_steps):
            # Wait for the preloaded batch to be ready
            batch_data = self.get_batch(train_dataloader_iter)

            # Accumulate token counts for this micro-batch (no-op unless enabled).
            self.token_counter.update(batch_data)

            # setup loss ctx
            self.set_loss_func(batch_data)

            # Determine if this is the last step of gradient accumulation
            is_last_step = step == args.training.gradient_accumulation_steps - 1
            if ps.fully_shard_parallel_size > 1:
                configure_hsdp_gradient_sync(self.model, is_last_step)
            else:
                configure_ddp_gradient_sync(self.model, is_last_step)

            # forward step
            TrainingContext().set_training_stage(TrainingStage.FORWARD)
            output = self.model(**batch_data, use_cache=False)
            # Vision pixel data is dead after forward (backward only needs the
            # tower's saved activations and its input): release the batch-side
            # reference early instead of keeping the full pixel_values (~3-11 GiB
            # at 1M pack) alive for the whole step. Under image DP the tower only
            # keeps a 1/K cloned subset, so the full tensor is reclaimable here.
            # Pure lifetime management.
            batch_data.pop("pixel_values", None)
            batch_data.pop("pixel_values_videos", None)
            loss = output.loss / args.training.gradient_accumulation_steps
            # Preserve the native metric: model loss before framework MTP weighting.
            total_base_loss += loss.detach()

            if global_aux_loss_enabled:
                output_aux_loss = getattr(output, 'aux_loss', None)
                lm_loss = output.loss.detach()
                if isinstance(output_aux_loss, torch.Tensor):
                    lm_loss = lm_loss - args.features.loss_cfg.router_aux_loss_coef * output_aux_loss.detach().to(
                        lm_loss.device
                    )
                total_lm_loss += lm_loss / args.training.gradient_accumulation_steps

            # mtp loss
            mtp_loss = getattr(output, 'mtp_loss', None)
            if mtp_loss is not None:
                final_mtp_loss = torch.mean(torch.stack(mtp_loss)) / args.training.gradient_accumulation_steps
                loss = loss + final_mtp_loss * args.model.mtp_loss_scaling_factor
                if all_mtp_loss is None:
                    all_mtp_loss = [torch.zeros_like(loss) for loss in mtp_loss]
                for i in range(len(mtp_loss)):
                    all_mtp_loss[i] += mtp_loss[i] / args.training.gradient_accumulation_steps

            total_loss += loss.detach()

            # Backward
            TrainingContext().set_training_stage(TrainingStage.BACKWARD)
            loss.backward()
            # Start H2D for the next batch after backward so the device memory is
            # allocated only after the current activations are free.
            if hasattr(train_dataloader_iter, 'trigger_h2d') and callable(getattr(train_dataloader_iter, 'trigger_h2d')):
                train_dataloader_iter.trigger_h2d()

            if getattr(output, 'aux_loss', None) is not None:
                aux_loss = output.aux_loss / args.training.gradient_accumulation_steps
                total_aux_loss = aux_loss if total_aux_loss is None else total_aux_loss + aux_loss

        # log dict for loss
        loss_dict = {}

        # Average loss across data parallel group
        total_base_loss = self.average_losses_across_data_parallel_group([total_base_loss])
        total_loss = self.average_losses_across_data_parallel_group([total_loss])
        loss_dict["loss"] = total_base_loss.item()
        loss_dict["total loss"] = total_loss.item()

        if global_aux_loss_enabled:
            total_lm_loss = self.average_losses_across_data_parallel_group([total_lm_loss])
            loss_dict["lm loss"] = total_lm_loss.item()
            if total_aux_loss is not None:
                num_layers = self.get_router_aux_loss_num_layers_for_logging()
                logged_aux_loss = average_global_aux_loss_for_logging(
                    total_aux_loss, ps.get_hsdp_group()
                )
                loss_dict["aux loss"] = (logged_aux_loss / num_layers).item()

        if all_mtp_loss:
            for i in range(len(all_mtp_loss)):
                all_mtp_loss[i] = self.average_losses_across_data_parallel_group([all_mtp_loss[i]])
                loss_dict[f"mtp_{i+1} loss"] = all_mtp_loss[i].item()

        if not global_aux_loss_enabled and total_aux_loss:
            loss_dict["aux loss"] = total_aux_loss.item()

        return loss_dict

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataloader is None:
            return None, 0

        loss_sum = 0.0
        local_steps = 0

        was_training = self.model.training
        self.model.eval()

        try:
            for batch_data in self.val_dataloader:
                if self.is_global_router_aux_loss_enabled():
                    reset_global_aux_loss_tracker()
                param_dtype = self.args.parallel.fsdp_plan.param_dtype
                batch_data = move_to_device(batch_data, get_dtype(param_dtype) if param_dtype else None)
                self.set_loss_func(batch_data)

                output = self.model(**batch_data, use_cache=False)
                loss_sum = loss_sum + output.loss.detach().float()
                local_steps += 1

        finally:
            if was_training:
                self.model.train()

        if local_steps == 0:
            return None, 0

        ps = get_parallel_state()
        val_stats = torch.stack([loss_sum, loss_sum.new_tensor(local_steps)])
        torch.distributed.all_reduce(val_stats, group=ps.get_dp_group())
        val_loss = val_stats[0] / val_stats[1]

        return val_loss, int(val_stats[1].item())

    def train(self):
        """Main training loop."""
        args = self.args
        if args.training.val_interval > 0 and self.val_dataloader is None:
            raise ValueError(
                "`val_interval > 0` but val_dataloader is None. "
                "Please provide validation dataset or set val_interval to 0."
            )

        # Get data iterator
        train_dataloader_iter, _, _ = build_iterations(self.train_dataloader)
        param_dtype = get_dtype(args.parallel.fsdp_plan.param_dtype) if args.parallel.fsdp_plan.param_dtype else None

        # Preload data
        if args.data and args.data.dataloader_param.enable_preload:
            # Pass state_dict_fn to let Preloader capture dataloader state matching training progress
            # (Preloader.last_consumed_state) after each batch consumption, before next prefetch starts.
            # Without it, live dataloader position will stay one batch ahead of training progress due to prefetching.
            train_dataloader_iter = Preloader(
                train_dataloader_iter,
                param_dtype=param_dtype,
                state_dict_fn=self.train_dataloader.state_dict,
            )

        self.model.train()
        prime_cpu_affinity_binding()
        if self.on_train_start is not None:
            self.on_train_start()
        if args.training.manual_gc_interval > 0:
            gc.disable()
            gc.collect()

        # --- Train Loop ---
        curr_step_lr = self.lr_scheduler.get_last_lr()[0]
        while self.iteration < args.training.train_iters:
            # Record memory usage if enabled
            memory_profiler.step()
            start_time = get_time(barrier=True)

            if self.args.parallel.fsdp_plan.pregather:
                pregather_fsdp_params(self.model)

            loss_dict = self.train_step(train_dataloader_iter)

            # Clip gradients when clip_grad>0 and get total grad_norm. Per-layer
            # gradient norms (not zero-cost, off by default) are computed inside
            # clip_grad_norm BEFORE clipping, so they are the raw, unclipped
            # values; they are collected only on log steps (same condition that
            # triggers training_log, keeping the collective matched on all ranks).
            per_layer_stats = {}
            collect_per_layer = (
                args.tools.metrics.grad_norm_per_layer
                and self.is_log_iteration(self.iteration + 1)
            )
            grad_norm = clip_grad_norm(
                self.model,
                max_norm=args.training.clip_grad,
                foreach=args.training.clip_grad_foreach,
                per_layer_stats=per_layer_stats if collect_per_layer else None,
            )

            # Update parameters
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()

            # Per-step boundary hook: fired exactly once per training step
            if self.on_step_end is not None:
                self.on_step_end()

            # Update training state
            self.consumed_train_samples += args.training.global_batch_size
            self.iteration += 1

            # Calculate iteration time
            elapsed_time_per_iteration = get_time(barrier=True) - start_time

            # Stop profiling if enabled
            profiler.step()

            # Logging
            if self.is_log_iteration(self.iteration):
                self.training_log(
                    self.iteration,
                    elapsed_time_per_iteration,
                    curr_step_lr,
                    self.consumed_train_samples,
                    loss_dict,
                    grad_norm,
                    per_layer_stats=per_layer_stats if collect_per_layer else None,
                )

            # Report memory after optimizer state has been initialized.
            if self.iteration == MEMORY_REPORT_ITERATION:
                report_memory('(after {} iterations)'.format(self.iteration))

            curr_step_lr = self.lr_scheduler.get_last_lr()[0]

            # Save checkpoint at specified intervals
            if (
                args.training.save
                and args.training.save_interval > 0
                and self.iteration % args.training.save_interval == 0
            ):
                # With enable_preload, use Preloader‑captured dataloader state at batch consumption, which aligns with training progress.
                dataloader_state = getattr(train_dataloader_iter, "last_consumed_state", None)
                self.save(self.iteration, self.consumed_train_samples, dataloader_state)
            # Validation at specified intervals
            if (
                args.training.val_interval > 0
                and self.val_dataloader is not None
                and self.iteration % args.training.val_interval == 0
            ):
                self._run_validation(self.iteration)

            if self.args.training.manual_gc_interval > 0 and self.iteration % self.args.training.manual_gc_interval == 0:
                gc.collect()

        # Stop profiling if enabled
        profiler.stop()
        memory_profiler.stop()
        metrics.close()
        # Final save after training completes
        if args.training.save:
            # Skip if the final iteration was already saved at an interval boundary
            if not (args.training.save_interval > 0 and self.iteration % args.training.save_interval == 0):
                dataloader_state = getattr(train_dataloader_iter, "last_consumed_state", None)
                self.save(self.iteration, self.consumed_train_samples, dataloader_state)

    def _run_validation(self, iteration):
        print_rank(logger.info, f"Running validation at iteration {iteration}...")

        val_loss, val_steps = self.evaluate()

        if val_loss is not None:
            log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
            log_string += f" ** validation after iteration {iteration} **"
            log_string += f" | validation steps: {val_steps} |"
            log_string += f" validation loss: {val_loss.item():.6E} |"

            print_rank(logger.info, log_string)
            metrics.record(iteration, {"val_loss": val_loss.item()}, kind="scalar", prefix="val")
        else:
            print_rank(logger.warning, f"Validation returned no results at iteration {iteration}")

    def training_log(
        self, iteration, elapsed_time_per_iteration, curr_step_lr, consumed_train_samples, loss_dict, grad_norm,
        per_layer_stats=None,
    ):
        args = self.args
        log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        log_string += ' iteration {:8d}/{:8d} |'.format(iteration, args.training.train_iters)
        log_string += ' consumed samples: {:12d} |'.format(consumed_train_samples)
        log_string += ' elapsed time per iteration (ms): {:.1f} |'.format(elapsed_time_per_iteration * 1000.0)
        log_string += ' learning rate: {:.6E} |'.format(curr_step_lr)
        log_string += ' global batch size: {:5d} |'.format(args.training.global_batch_size)
        for name, value in loss_dict.items():
            log_string += f" {name}: {value:.6E} |"

        if grad_norm is not None:
            log_string += ' grad norm: {:.3f} |'.format(grad_norm)

        print_rank(logger.info, log_string)

        # Overall training scalars go through the unified metrics entry point;
        # the training loop does not need to know they land in TensorBoard.
        # All writes happen here, gated by training.log_interval (the caller of
        # this function), so there is a single, consistent write frequency.
        # Overall scalars are already reduced across the DP group, so the main
        # rank writes them directly.
        scalars = dict(loss_dict)
        scalars["learning_rate"] = curr_step_lr
        scalars["consumed_samples"] = consumed_train_samples
        scalars["elapsed_time_ms"] = elapsed_time_per_iteration * 1000.0
        if grad_norm is not None:
            scalars["grad_norm"] = grad_norm
        metrics.record(iteration, scalars, kind="scalar", prefix="train")

        # Per-layer gradient norm distribution across DP replicas (ave), computed
        # inside clip_grad_norm before clipping. The grad_norm_per_layer switch is
        # checked inside the handler.
        if per_layer_stats:
            per_layer_scalars = {}
            for group, stats in per_layer_stats.items():
                per_layer_scalars[f"{group}/ave"] = stats["ave"]
            metrics.record(iteration, per_layer_scalars, kind="per_layer")

        # Per-step token counts as overall scalars. The `tokens` family reports what
        # the step processed in total, so the counter sums the per-rank counts over
        # the DP group (see TokenCounter.step_totals). Reading a counter materialises
        # it (one device sync), so read each one once and reuse it.
        valid_tokens = self.token_counter.valid
        padding_tokens = self.token_counter.padding
        total_tokens = self.token_counter.total
        if args.tools.metrics.token_stats:
            # The handler gates on this switch as well, but step_totals needs a
            # collective, so it is checked here to keep that off when unrequested.
            metrics.record(iteration, self.token_counter.step_totals(), kind="scalar", prefix="tokens")

        # The same per-rank payload feeds both records below; the handler owns their
        # switches and decides what to render from it.
        per_rank_tokens = {
            "valid_tokens": valid_tokens,
            "padding_tokens": padding_tokens,
            "total_tokens": total_tokens,
        }
        # Per-rank distribution (min/max/ave/std across ranks).
        metrics.record(iteration, per_rank_tokens, kind="per_rank")
        # Per-rank detail: one curve per rank, the per-step rank histogram and the
        # rank x step heatmap, all rendered from a single gather.
        metrics.record(iteration, per_rank_tokens, kind="per_rank_detail")

    def load(self):
        """Load checkpoint and restore training state."""
        args = self.args
        iteration, consumed_train_samples = 0, 0

        state = {"model": self.model, "extra_state": {}}  # cannot be None
        if not args.training.no_load_optim:
            state["optimizer"] = self.optimizer

        release = self.load_checkpointer.load(
            path=args.training.load,
            state=state,
            load_rank0_and_broadcast=args.training.load_rank0_and_broadcast,
            load_strict=args.training.load_strict,
            enable_lora=args.training.lora.enable,
            model_id=args.model.model_id,
            mtp_num_layers=args.model.mtp_num_layers,
        )

        if not release:
            iteration = state["extra_state"]["iteration"]
            consumed_train_samples = state["extra_state"]["consumed_train_samples"]

            self.lr_scheduler.load_state_dict(state["extra_state"]["lr_scheduler"])
            if self.train_dataloader is not None:
                self.train_dataloader.load_state_dict(state["extra_state"]["train_dataloader"])
            if not args.training.no_load_rng:
                if "torch_rng_state" not in state["extra_state"]:
                    print_rank(logger.warning, "No RNG state found in checkpoint, skipping RNG loading")
                else:
                    torch.set_rng_state(state["extra_state"]["torch_rng_state"])
            if not args.training.no_load_optim:
                # [fix #3] saved_optim defaults to True for checkpoints saved before
                # this flag existed (backward compatible). When False, the user asked
                # to load optimizer but none was saved -> optimizer starts cold ->
                # may diverge silently. Mirror the RNG guard above.
                if not state["extra_state"].get("saved_optim", True):
                    print_rank(
                        logger.warning,
                        "Optimizer state was not saved in this checkpoint "
                        "(no_save_optim=true at save time) but no_load_optim=false "
                        "at load: optimizer starts from scratch (cold Adam), which "
                        "may cause divergence. Set no_load_optim=true to acknowledge."
                    )
            if "npu_rng_state" in state["extra_state"]:
                try:
                    import torch_npu
                    torch_npu.npu.set_rng_state(state["extra_state"]["npu_rng_state"])
                except ImportError:
                    print_rank(logger.debug, "torch_npu not available, skipping device (NPU) RNG state restore")
            else:
                print_rank(logger.warning, "No device (NPU) RNG state found in checkpoint, device RNG not restored")

        # Synchronize all processes after loading
        torch.distributed.barrier()

        return iteration, consumed_train_samples

    def save(self, iteration, consumed_train_samples, dataloader_state=None):
        """Save checkpoint with model, optimizer, and training state.

        Args:
            iteration: Current training iteration.
            consumed_train_samples: Number of consumed samples.
            dataloader_state: Dataloader state aligned with training progress, defaults to None.
        """
        args = self.args
        save_ckpt_dtype = (
            get_dtype(args.training.save_ckpt_dtype)
            if args.training.save_ckpt_dtype
            else None
        )

        if args.training.lora.enable and args.training.lora.lora_save_only:
            self.lora_weight_manager.save_lora_only(
                save_path=args.training.save,
                iteration=iteration,
                save_ckpt_dtype=save_ckpt_dtype,
            )
            # Synchronize all processes after saving
            torch.distributed.barrier()
            return

        if dataloader_state is None:
            dataloader_state = self.train_dataloader.state_dict()

        # Default save behavior (full model)
        state = {
            "model": self.model,
            "extra_state": {
                "iteration": iteration,
                "consumed_train_samples": consumed_train_samples,
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "train_dataloader": dataloader_state,
            },
        }
        if not args.training.no_save_optim:
            state["optimizer"] = self.optimizer
        # [fix #3] record whether optimizer was saved so the load path can detect
        # save/load asymmetry (no_save_optim=true at save, no_load_optim=false at
        # load), which otherwise silently leaves optimizer state at zero.
        state["extra_state"]["saved_optim"] = not args.training.no_save_optim
        if not args.training.no_save_rng:
            state["extra_state"]["torch_rng_state"] = torch.get_rng_state()
            try:
                import torch_npu
                state["extra_state"]["npu_rng_state"] = torch_npu.npu.get_rng_state()
            except ImportError:
                print_rank(logger.debug, "torch_npu not available, skipping device (NPU) RNG state save")
        self.save_checkpointer.save(
            args.training.save,
            state=state,
            iteration=iteration,
            save_async=args.training.save_async,
            enable_lora=args.training.lora.enable,
            lora_alpha=args.training.lora.alpha,
            lora_rank=args.training.lora.rank,
            save_ckpt_dtype=save_ckpt_dtype,
            model_assets_dir=args.model.model_name_or_path,
            model_id=args.model.model_id,
            mtp_num_layers=args.model.mtp_num_layers,
        )

        # Synchronize all processes after saving
        torch.distributed.barrier()
