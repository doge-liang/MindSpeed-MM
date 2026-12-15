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

import logging
import types
from functools import partial

import torch
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.log import print_rank
from mindspeed_mm.fsdp.params.parallel_args import VocabPlanConfig
from mindspeed_mm.fsdp.utils.device import get_device_type
from mindspeed_mm.fsdp.utils.str_match import module_name_match
from mindspeed_mm.fsdp.utils.utils import is_host_resident_param
from mindspeed_mm.fsdp.utils.dtype import get_dtype

from . import vocab_stream
from .constants import HOST_RESIDENT_HINT
from .vocab_dispatcher import get_vocab_split_dispatcher, vp_lookup
from .vocab_row_fetch import DeviceRowFetcher, HostRowFetcher
from .vocab_sparse_grad import VocabRowGrad


logger = logging.getLogger(__name__)


def set_host_resident(model: torch.nn.Module, host_resident: bool, hint: str = HOST_RESIDENT_HINT) -> list:
    """Remove the n-gram embedding from ``model._no_placement_params``, or leave it declared.

    Qwen3.8 declares ``ple.ple_embedding.ngram_embedding.weight`` there, which keeps the embedding in cpu
    memory. With ``host_resident=False`` that entry is dropped, so the embedding is no longer pinned to the
    cpu and its placement follows the rest of the model; ``True`` is a no-op. Returns the entries found,
    which the caller uses to log the embedding; ``hint`` is the substring that finds them.
    """
    declared = [pattern for pattern in getattr(model, "_no_placement_params", None) or []
                if hint in pattern]
    if not host_resident and declared:
        model._no_placement_params = [pattern for pattern in model._no_placement_params
                                      if pattern not in declared]
    return declared


def get_vp_modules(model: torch.nn.Module, plan: VocabPlanConfig):
    """Apply-module names and modules, in plan order, one entry per module."""
    vp_modules = []
    seen = set()
    for pattern in plan.apply_modules:
        matched = []
        for name, module in model.named_modules():
            if module_name_match(pattern, name):
                if not (callable(getattr(module, "vp_forward", None))
                        or callable(getattr(module, "_compute_ngram_ids", None))):
                    raise TypeError(
                        f"[Vocabulary Parallel] Module <{name}> must implement `_compute_ngram_ids` "
                        f"(or a full `vp_forward`)."
                    )
                matched.append((name, module))
        if not matched:
            print_rank(logger.warning, f"[Vocabulary Parallel] No module matched pattern <{pattern}>.")
        for name, module in matched:
            if id(module) in seen:
                continue
            seen.add(id(module))
            print_rank(logger.info, f"[Vocabulary Parallel]: Apply VP to module <{name}>")
            vp_modules.append((name, module))
    if not vp_modules:
        raise ValueError(
            "[Vocabulary Parallel] vocab_plan.apply_modules matched no module: check the pattern(s) "
            f"{list(plan.apply_modules)}."
        )
    return vp_modules


def prefetched_rows(module, prefetched, input_ids):
    """The rows of a prefetched lookup when it belongs to this batch, else ``None``.

    A prefetch built for another batch (``chunk_mbs`` slices the batch inside the decoder stack) is
    not this layer's, so the caller looks its own rows up instead. Split prefetches arrive as a pending
    record and are finished here.
    """
    if prefetched is None:
        return None
    from .vocab_dispatcher import PendingLookup, get_vocab_split_dispatcher

    batch_size = (
        prefetched.batch_size if isinstance(prefetched, PendingLookup) else prefetched.shape[0]
    )
    if batch_size != input_ids.shape[0]:
        return None
    if isinstance(prefetched, PendingLookup):
        _, finish = get_vocab_split_dispatcher(prefetched.dispatcher)
        return finish(module.ngram_embedding, prefetched).flatten(-2)
    return prefetched


def get_vp_forward_fn(vp_group, vp_plan):
    """Forward for a module that only hashes, mirroring ``expert_parallel``'s experts_forward_fn.

    It also takes the prefetched rows when the model hands them in, so a model without its own
    ``vp_forward`` gets the same recomputation-saving path.
    """

    def vp_forward(self, input_ids, past_key_values=None, prefetched=None, cu_seqlens=None, **kwargs):
        rows = prefetched_rows(self, prefetched, input_ids)
        if rows is not None:
            return rows
        return vp_lookup(self, input_ids, past_key_values, vp_group, vp_plan, cu_seqlens=cu_seqlens)

    return vp_forward


def vp_prefetch(module, input_ids, past_key_values, vp_group, vp_plan, *, cu_seqlens=None):
    """Look this layer's rows up ahead of the layer and hand them back as a value.

    The model passes the result into the decoder layer, so it becomes one of the checkpointed
    function's inputs: the recomputation pass reuses it instead of hashing and routing the ids again,
    which keeps a non-reentrant checkpoint's saved-tensor set identical between the two passes.

    ``chunk_mbs`` is not supported: it slices the batch inside the decoder stack, where this
    ahead-of-the-stack call cannot see the micro-batches.
    """
    if not vp_plan.prefetch:
        return None
    hash_kwargs = {} if cu_seqlens is None else {"cu_seqlens": cu_seqlens}
    ngram_ids = module._compute_ngram_ids(input_ids, past_key_values, **hash_kwargs)
    prepare, finish = get_vocab_split_dispatcher(vp_plan.dispatcher)
    pending = prepare(module.ngram_embedding, ngram_ids, vp_group, vp_plan)
    if vp_plan.prefetch_split:
        # The layer finishes the lookup, so the copy overlaps the layers in between as before.
        return pending
    return finish(module.ngram_embedding, pending).flatten(-2)


def bind_vp_forward(module, vp_plan, vp_group, name: str) -> None:
    """Route the layer's lookup through the vocabulary-parallel forward (mirrors expert_parallel.py).

    A module may provide ``vp_forward`` itself; otherwise it only has to hash and the lookup is
    installed around ``_compute_ngram_ids``. ``vp_prefetch`` is what the model calls ahead of the
    decoder stack; its result travels into the layer as an input (see ``vp_prefetch``).
    """
    if callable(getattr(module, "vp_forward", None)):
        module.forward = partial(module.vp_forward, vp_group=vp_group, vp_plan=vp_plan)
    elif callable(getattr(module, "_compute_ngram_ids", None)):
        module.forward = types.MethodType(get_vp_forward_fn(vp_group, vp_plan), module)
    else:
        raise TypeError(
            f"[Vocabulary Parallel] module <{name}> must implement `_compute_ngram_ids` (or a full "
            f"`vp_forward`) so the lookup knows which rows to fetch."
        )
    # module goes in positionally: a keyword binding would collide with the call's first argument.
    module.vp_prefetch = partial(vp_prefetch, module, vp_group=vp_group, vp_plan=vp_plan)


def _register_vocab_weight(embedding, local_weight, mesh) -> None:
    """Expose the global table to DCP while sharing the VP owner's local storage."""
    distributed = DTensor.from_local(
        local_weight,
        mesh,
        (Shard(0), Replicate(), Replicate()),
        shape=torch.Size((embedding.num_embeddings, embedding.embedding_dim)),
        stride=(embedding.embedding_dim, 1),
        run_check=False,
    )
    embedding.register_parameter(
        "weight", torch.nn.Parameter(distributed, requires_grad=embedding.weight.requires_grad)
    )


def _exclude_vocab_embeddings_from_fsdp(model, fsdp_plan, embeddings) -> None:
    """Keep VP weights out of ancestor FSDP units without dropping shared wildcard rules."""
    names = {name for name, _ in embeddings}
    ignored = fsdp_plan.ignored_modules or []
    fsdp_plan.ignored_modules = ignored + [name for name, _ in embeddings if name not in ignored]

    # An explicit FSDP plan containing only VP tables would otherwise match no remaining modules.
    vp_only = set()
    for pattern in fsdp_plan.apply_modules or []:
        if any(module_name_match(pattern, name) for name in names):
            matches = {name for name, _ in model.named_modules() if module_name_match(pattern, name)}
            if matches <= names:
                vp_only.add(pattern)
    if vp_only:
        fsdp_plan.apply_modules = [pattern for pattern in fsdp_plan.apply_modules if pattern not in vp_only]


def _setup_device_embedding(model, embedding, weight_name, window) -> None:
    """Keep the embedding on the accelerator, sharded over the vocabulary group.

    This is the layout of the device-resident baseline: an ordinary vocabulary-parallel parameter whose
    gradient comes back dense from the return all-to-all. Nothing accumulates rows on the cpu, so the
    sparse ledger and its merge stay out of the way (see ``get_vocab_embeddings``, which only reports
    embeddings that own a ledger).
    """
    weight = embedding.weight

    # Allocate this rank's window directly: the model is built on meta, so this real allocation is what
    # the weight loader fills and what FSDP leaves alone. Zeros keeps both placements bit-identical.
    local_weight = torch.zeros(window, embedding.embedding_dim, dtype=weight.dtype,
                               device=get_device_type())
    _register_vocab_weight(embedding, local_weight, get_parallel_state().vocab_device_mesh)
    embedding._vp_fetcher = DeviceRowFetcher()

    set_host_resident(model, host_resident=False)
    print_rank(
        logger.info,
        f"[Vocabulary Parallel] embedding on device: <{weight_name}> sharded over the vocabulary group "
        f"({window} rows/rank, {weight.dtype}), dense row gradient, no host ledger",
    )


def vocab_parallelize_modules(
    model: torch.nn.Module,
    vp_mesh: DeviceMesh,
    plan: VocabPlanConfig,
    fsdp_plan=None,
) -> torch.nn.Module:
    # The embedding stays fp32 in CPU memory; the lookup hands rows back in the dtype the FSDP
    # mixed-precision policy would have produced, so the caller does not pass it separately.
    param_dtype = getattr(fsdp_plan, "param_dtype", None) if fsdp_plan is not None else None
    output_dtype = get_dtype(param_dtype) if param_dtype else None
    vp_modules = get_vp_modules(model, plan)

    # Only the backward host<->device copies use the side stream (see vocab_stream).
    vocab_stream.configure(plan.async_offload)
    vp_group = vp_mesh.get_group()
    vp_rank = torch.distributed.get_rank(vp_group)
    vp_size = torch.distributed.get_world_size(vp_group)
    divide_factor = float(get_parallel_state().fully_shard_parallel_size)

    embeddings = []
    for name, module in vp_modules:
        embedding = module.ngram_embedding
        if isinstance(embedding.weight, DTensor):
            raise RuntimeError("[Vocabulary Parallel] Embedding weight is already distributed.")
        window = _check_embedding_options(embedding, vp_size)
        # The row window and the loss normalization are layout-independent: every rank owns one window
        # and the return all-to-all divides by the ranks the loss is averaged over.
        embedding._vp_vocab_start_index = vp_rank * window
        embedding._vp_vocab_end_index = (vp_rank + 1) * window
        embedding._vp_gradient_divide_factor = divide_factor
        embedding._vp_output_dtype = output_dtype
        embedding._vp_host_resident = plan.host_by_cpu

        embedding_name = f"{name}.ngram_embedding"
        weight_name = f"{embedding_name}.weight"
        if plan.host_by_cpu:
            _setup_host_embedding(model, embedding, weight_name, plan, window)
        else:
            _setup_device_embedding(model, embedding, weight_name, window)
        bind_vp_forward(module, plan, vp_group, name)
        embeddings.append((embedding_name, embedding))

    if fsdp_plan is not None:
        _exclude_vocab_embeddings_from_fsdp(model, fsdp_plan, embeddings)

    # The per-step paths (optimizer member, clipping) read this instead of walking the module tree.
    model._vocab_embeddings = embeddings
    if any(embedding._vp_host_resident for _, embedding in embeddings):
        # What the sparse member optimizes: the embedding parameters and the ledgers feeding them.
        model._cpu_sparse_params = [(embedding.weight, embedding._vp_row_grad)
                                    for _, embedding in embeddings if embedding._vp_host_resident]
    return model


def _check_embedding_options(embedding, vp_size) -> int:
    """Validate the nn.Embedding options and return this rank's window size."""
    if embedding.max_norm is not None:
        raise ValueError("[Vocabulary Parallel] nn.Embedding.max_norm is not supported.")
    if embedding.scale_grad_by_freq:
        raise ValueError("[Vocabulary Parallel] nn.Embedding.scale_grad_by_freq is not supported.")
    if embedding.sparse:
        raise ValueError(
            "[Vocabulary Parallel] nn.Embedding(sparse=True) is not used here: the row-sparse "
            "gradient is assembled by the dispatcher from the touched rows (see VocabRowGrad), "
            "which is the layout the sparse optimizer expects. Remove the flag."
        )
    if embedding.padding_idx is not None:
        raise ValueError("[Vocabulary Parallel] nn.Embedding.padding_idx is not supported.")
    if embedding.num_embeddings % vp_size != 0:
        raise ValueError(
            f"num_embeddings ({embedding.num_embeddings}) must be divisible by vocab parallel size "
            f"({vp_size})."
        )
    return embedding.num_embeddings // vp_size


def _setup_host_embedding(model, embedding, weight_name, plan, window) -> None:
    """Keep one pinned row window per VP rank and collect sparse gradients on the host."""
    if not is_host_resident_param(model, weight_name):
        # Vocabulary parallelism owns this parameter's placement, so it declares the pattern here:
        # every model would otherwise have to list it (Qwen3.8 does, new models need not).
        model._no_placement_params = list(getattr(model, "_no_placement_params", None) or []) + [
            weight_name
        ]
        print_rank(
            logger.info,
            f"[Vocabulary Parallel] declaring <{weight_name}> host-resident in "
            f"model._no_placement_params",
        )

    weight = embedding.weight
    if not weight.is_meta and weight.shape[0] != window:
        raise RuntimeError(
            "[Vocabulary Parallel] sharding an existing full embedding would discard its values. "
            "Set training.init_model_with_meta_device: true."
        )
    # A singleton FSDP shard would copy the window into pageable storage.
    parallel_state = get_parallel_state()
    if not weight.is_meta and weight.is_pinned():
        local_weight = weight.detach()
    else:
        local_weight = torch.empty(window, embedding.embedding_dim, dtype=weight.dtype,
                                   device="cpu", pin_memory=True)
        if not weight.is_meta:
            local_weight.copy_(weight.detach())
    _register_vocab_weight(embedding, local_weight, parallel_state.vocab_host_mesh)

    if embedding.weight.dtype != torch.float32:
        print_rank(
            logger.warning,
            f"[Vocabulary Parallel] <{weight_name}> is {embedding.weight.dtype}, not fp32: "
            f"SparseAdam keeps its moments in the embedding's dtype, so the update loses precision "
            f"(the reference keeps an FP32 master). Leave model.dtype unset or set it to fp32.",
        )

    embedding._vp_row_grad = VocabRowGrad(
        # The ledger carries this rank's window, not the embedding's global shape.
        shape=(window, embedding.embedding_dim),
        group=parallel_state.get_vdp_group(),
        device=torch.device(get_device_type()),
        device_sort=plan.device_sort,
        device_merge=plan.device_merge,
    )
    embedding._vp_fetcher = HostRowFetcher()
    print_rank(
        logger.debug,
        f"[Vocabulary Parallel]: rank={parallel_state.get_vp_rank()}/{parallel_state.get_vp_group_size()}, "
        f"window={window}, vocab range=[{embedding._vp_vocab_start_index}, "
        f"{embedding._vp_vocab_end_index})",
    )
