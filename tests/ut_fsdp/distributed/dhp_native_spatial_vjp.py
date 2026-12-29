"""Compare dense, native static spatial and explicit-context visual VJPs on Gloo."""
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from test_qwen_dhp_video import tiny_config
from dhp_qwen_video_gloo import gloo_frame_attention
from mindspeed_mm.fsdp.distributed.context_parallel.dhp_runtime import DHPContext
from mindspeed_mm.fsdp.distributed.context_parallel import communication
from mindspeed_mm.fsdp.models.qwen3vl import modeling_qwen3_vl as qwen


def run():
    rank, size = dist.get_rank(), dist.get_world_size()
    ctx = DHPContext(dist.group.WORLD, tuple(range(size)), rank)
    singleton = None
    for r in range(size):
        group = dist.new_group([r])
        if r == rank:
            singleton = group
    # The candidate and dense oracle see only a CP1 model configuration. Bind
    # the native baseline's lookups in this test, never mutate any real mesh.
    plain = SimpleNamespace(is_cp_enable=lambda: False)
    static = SimpleNamespace(is_cp_enable=lambda: True, is_ring_enable=lambda: True,
                             is_ulysses_enable=lambda: False, get_ring_group_size=lambda: size,
                             get_ring_rank=lambda: rank, get_ring_group=lambda: ctx.group,
                             get_ulysses_group_size=lambda: 1, get_ulysses_group=lambda: singleton)
    torch.manual_seed(1714)
    ref = qwen.Qwen3VLForConditionalGeneration(tiny_config()).model
    base, cand = deepcopy(ref), deepcopy(ref)
    base.visual.config._attn_implementation = "flash_attention_2"
    # One temporal plane, split into 6+5+5 patches for a 3-rank run.
    grid = torch.tensor([[1,4,4]])
    pixels = torch.randn(16,96)
    def native_attention(module,q,k,v,attention_mask,scaling,dropout,seq_split_lens,**kwargs):
        tnd = [x[0].transpose(0,1) for x in (q,k,v)]
        y=gloo_frame_attention(*tnd, q.shape[1],scaling,dropout,ctx,seq_split_lens)
        return y.unsqueeze(0),None

    with patch.object(qwen,"get_parallel_state",return_value=plain):
        main, aux = ref.get_video_features(pixels,grid)
        oracle = [main[0],*aux]
        dys = [torch.randn_like(t) for t in oracle]
        torch.autograd.backward(oracle,dys)
    with patch.object(qwen,"get_parallel_state",return_value=static), \
         patch.object(communication,"get_parallel_state",return_value=static), \
         patch.object(qwen,"ALL_ATTENTION_FUNCTIONS",{"flash_attention_2":native_attention}):
        main,aux=base.get_video_features(pixels,grid)
        baseline=[main[0],*aux]
        torch.autograd.backward(baseline,[dy/size for dy in dys])
    with patch.object(qwen,"get_parallel_state",return_value=plain), \
         patch.object(qwen,"_spatial_video_attention",gloo_frame_attention):
        main,aux=cand._get_dhp_video_features(pixels,grid,ctx)
        candidate=[main[0],*aux]
        mask=(torch.arange(main[0].size(0)) % size == rank)[:,None]
        torch.autograd.backward(candidate,[dy*mask for dy in dys])
    differences={}
    for i,(x,b,c) in enumerate(zip(oracle,baseline,candidate)):
        torch.testing.assert_close(b,x,rtol=3e-4,atol=3e-5)
        torch.testing.assert_close(c,b,rtol=3e-4,atol=3e-5)
    native_params=dict(base.visual.named_parameters()); candidate_params=dict(cand.visual.named_parameters())
    for name,p in ref.visual.named_parameters():
        bg,cg=native_params[name].grad,candidate_params[name].grad
        differences[name]=(cg-bg).abs().max().item()
        torch.testing.assert_close(cg,bg,rtol=3e-4,atol=3e-5)
        reduced=cg.clone()
        dist.all_reduce(reduced)
        torch.testing.assert_close(reduced,p.grad,rtol=3e-4,atol=3e-5)
    worst=torch.tensor(max(differences.values()));dist.all_reduce(worst,op=dist.ReduceOp.MAX)
    if rank==0:
        print(f"PASS: full visual VJP, native spatial vs DHP explicit spatial vs dense, CP={size}, "
              f"all {len(differences)} parameter gradients; max native/DHP error {worst.item():.8g}",flush=True)


def check_direct_small_plane():
    # One patch is legal with a merge factor of one. Ring-TND cannot split
    # it over three ranks; the direct-call fallback must route its full VJP.
    rank, size = dist.get_rank(), dist.get_world_size()
    ctx = DHPContext(dist.group.WORLD, tuple(range(size)), rank)
    torch.manual_seed(8721)
    config = tiny_config()
    config.vision_config.spatial_merge_size = 1
    reference = qwen.Qwen3VLForConditionalGeneration(config).model
    candidate = deepcopy(reference)
    pixels = torch.randn(1, 96)
    grid = torch.tensor([[1, 1, 1]])
    plain = SimpleNamespace(is_cp_enable=lambda: False)
    with patch.object(qwen, "get_parallel_state", return_value=plain):
        main, aux = reference.get_video_features(pixels, grid)
        expected = [main[0], *aux]
        grads = [torch.randn_like(x) for x in expected]
        torch.autograd.backward(expected, grads)
        main, aux = candidate._get_dhp_video_features(pixels, grid, ctx)
        actual = [main[0], *aux]
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        # Only the last text rank owns this input. The vision group leader
        # should nevertheless get the complete gradient; other VJPs are zero.
        torch.autograd.backward(actual, [dy if rank == size - 1 else torch.zeros_like(dy) for dy in grads])
    oracle = dict(reference.visual.named_parameters())
    for name, p in candidate.visual.named_parameters():
        expected = oracle[name].grad if rank == 0 else torch.zeros_like(oracle[name].grad)
        torch.testing.assert_close(p.grad, expected, rtol=3e-4, atol=3e-5)
    if rank == 0:
        print("PASS: direct CP with insufficient spatial patches selects replicated CP1, full leader/zero nonleader VJPs", flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    dist.init_process_group("gloo",timeout=timedelta(minutes=3))
    try:
        run()
        check_direct_small_plane()
    finally: dist.destroy_process_group()
