"""FastVideo H3 VSA on Diffusers, including explicit Ulysses collectives.

The pinned upstream FastVideo H3 implementation is used for attention math.
Multi-rank execution shards only the attention operation; other H3 layers and
the hidden-state stream remain replicated. This is not a vLLM-Omni server.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import functools
import hashlib
import importlib.util
import logging
import math
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from ..profiles import SUPPORTED_DEVICE_COUNTS
from .rope import try_rope_pair

PINS = {
    'abstract.py': '6c7ed11857958fa332e375bf3acecc700735a6830a4ce64f989a32bbdc5b9b20',
    'video_sparse_attn.py': 'd1c0047f42568af900ccf5a1d4450d89163f9ed3524ae5d85b6b8e592fb44415',
    'video_sparse_attn_h3.py': 'b7c6d4e470ee232b50d16d71c2b21806f414f9baa4447434b2da66c94dc0fab9',
}


def _fastvideo_root():
    supplied = os.environ.get('H3_FASTVIDEO_ROOT')
    if supplied:
        return Path(supplied).expanduser().resolve(strict=True)
    spec = importlib.util.find_spec('fastvideo')
    if spec is None or spec.origin is None:
        raise RuntimeError('Install the pinned FastVideo source or set H3_FASTVIDEO_ROOT')
    return Path(spec.origin).resolve().parent.parent


def _native():
    import torch
    root = _fastvideo_root()
    backend = root / 'fastvideo' / 'attention' / 'backends'
    for name, expected in PINS.items():
        path = backend / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Incompatible FastVideo source: {path}')
    os.environ.update(FASTVIDEO_VSA_SM100A='0', FASTVIDEO_VSA_CUTEDSL='0',
                      FASTVIDEO_VSA_TRITON='1', FASTVIDEO_KERNEL_VSA_FORCE_TRITON='1',
                      FASTVIDEO_VSA_TK='0')
    kernel_path = root / 'fastvideo-kernel' / 'python'
    if kernel_path.is_dir() and str(kernel_path) not in sys.path:
        sys.path.insert(0, str(kernel_path))
    from fastvideo_kernel.block_sparse_attn import block_sparse_attn
    from fastvideo_kernel.triton_kernels.index import map_to_index
    spec = importlib.util.spec_from_file_location('_h3_release_fastvideo_abstract', backend/'abstract.py')
    abstract = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = abstract
    spec.loader.exec_module(abstract)
    native = ModuleType('_h3_release_fastvideo_native')
    sys.modules[native.__name__] = native
    native.__dict__.update(torch=torch, dataclass=dataclass, functools=functools, math=math,
        os=os, Any=Any, AttentionImpl=abstract.AttentionImpl, AttentionMetadata=abstract.AttentionMetadata,
        AttentionMetadataBuilder=abstract.AttentionMetadataBuilder, layer_idx_from_prefix=abstract.layer_idx_from_prefix,
        VSA_TILE_SIZE=(4,4,4), VSA_H3_TILE_SIZE=(4,8,8), _TILE_ELEMS=256,
        VSA_H3_TILE_SHAPES={256:(4,8,8),64:(4,4,4)}, VSA_SM100A_ENV='FASTVIDEO_VSA_SM100A',
        block_sparse_attn_64_bhsd=block_sparse_attn, block_sparse_attn_256_bshd=None,
        map_to_index=map_to_index, _sm100a=None, probe_enabled=lambda:None,
        logger=logging.getLogger(__name__))
    selections = {
        'video_sparse_attn.py': {'compute_topk','construct_variable_block_sizes','get_non_pad_index',
            'get_tile_partition_indices','scatter_into_tile_buf'},
        'video_sparse_attn_h3.py': {'_validate_h3_tile_geometry','_h3_tile_geometry',
            '_MiniMaxH3VSATileBufferHolder','MiniMaxH3VSAMetadata','MiniMaxH3VSAMetadataBuilder',
            '_pool_tiles','_build_block_mask','MiniMaxH3VSAImpl'},
    }
    for name, wanted in selections.items():
        tree = ast.parse((backend/name).read_text(), filename=str(backend/name))
        nodes = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
        if {n.name for n in nodes} != wanted:
            raise RuntimeError(f'Missing FastVideo H3 definitions: {name}')
        exec(compile(ast.Module(body=nodes,type_ignores=[]), str(backend/name), 'exec'), native.__dict__)
    return native


def _vllm_all_to_all():
    import inspect
    try:
        from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D
    except (ImportError, AttributeError) as exc:
        raise RuntimeError('Multi-rank CUDA H3 requires vLLM-Omni SeqAllToAll4D') from exc
    if not callable(getattr(SeqAllToAll4D,'apply',None)):
        raise RuntimeError('vLLM-Omni SeqAllToAll4D has no callable apply')
    try:
        signature=inspect.signature(SeqAllToAll4D.forward)
        signature.bind(None,object(),object(),2,1,False)
        if tuple(signature.parameters)[:6] != ('ctx','group','input','scatter_idx','gather_idx','use_sync'):
            raise TypeError('unexpected Ulysses argument names/order')
    except (AttributeError,TypeError,ValueError) as exc:
        raise RuntimeError('Incompatible vLLM-Omni SeqAllToAll4D API; expected '
                           'forward(ctx, group, input, scatter_idx, gather_idx, use_sync=False)') from exc
    return SeqAllToAll4D.apply


def _to_full_sequence(local, world):
    """Strict vLLM-Omni Ulysses [B,S/P,H,D] -> [B,S,H/P,D]."""
    import torch.distributed as dist
    b, slen, heads, dim = local.shape
    if heads % world:
        raise ValueError('H3 heads must divide the Ulysses world size')
    output = _vllm_all_to_all()(dist.group.WORLD, local.contiguous(), 2, 1, False)
    if tuple(output.shape) != (b,world*slen,heads//world,dim):
        raise RuntimeError('vLLM-Omni Ulysses forward returned an unexpected shape')
    return output.contiguous()


def _to_full_heads(local, world):
    """vLLM-Omni reverse Ulysses, then gather tokens for replicated H3."""
    import torch
    import torch.distributed as dist
    b, seq, heads, dim = local.shape
    if seq % world:
        raise ValueError('padded token length must divide the Ulysses world size')
    slen = seq//world
    chunk = _vllm_all_to_all()(dist.group.WORLD, local.contiguous(), 1, 2, False)
    if tuple(chunk.shape) != (b,slen,world*heads,dim):
        raise RuntimeError('vLLM-Omni Ulysses reverse returned an unexpected shape')
    chunk = chunk.contiguous()
    pieces = [torch.empty_like(chunk) for _ in range(world)]
    dist.all_gather(pieces, chunk)
    return torch.cat(pieces, dim=1)


class _Audit:
    def __init__(self, native, blocks, raw_shape, video_grid, prefix, world):
        self.native, self.blocks, self.raw_shape = native, blocks, raw_shape
        self.video_grid, self.prefix, self.world = tuple(video_grid), tuple(prefix), world
        self.builder = native.MiniMaxH3VSAMetadataBuilder()
        self.metadata = None
        self.steps = 0
        self.calls = [0]*blocks
        self.mask_calls = 0
        self.kernel_calls = 0
        self.fused_rope_calls = 0
        original_mask = native._build_block_mask
        original_kernel = native.block_sparse_attn_64_bhsd
        def counted_mask(*args, **kwargs):
            result = original_mask(*args, **kwargs)
            self.mask_calls += 1
            return result
        def counted_kernel(*args, **kwargs):
            result = original_kernel(*args, **kwargs)
            self.kernel_calls += 1
            return result
        native._build_block_mask = counted_mask
        native.block_sparse_attn_64_bhsd = counted_kernel

    def begin(self, model, positional, kwargs):
        import torch
        text, audio, video = (kwargs['encoder_hidden_states'].shape[1],
                              kwargs['audio_hidden_states'].shape[1], kwargs['hidden_states'].shape[1])
        if (text,audio) != self.prefix or video != math.prod(self.video_grid):
            raise RuntimeError('H3 VSA text/audio/video geometry does not match request')
        if kwargs.get('num_condition_video_rows',0) != 0:
            raise RuntimeError('Conditioned video rows are not supported by this VSA route')
        device = kwargs['hidden_states'].device
        for name,start,count in (('text_indices',0,text),('audio_indices',text,audio),
                                 ('video_indices',text+audio,video)):
            if not torch.equal(kwargs[name], torch.arange(start,start+count,device=device)):
                raise RuntimeError('H3 packed VSA indices differ from native order: '+name)
        self.metadata = self.builder.build(current_timestep=self.steps,raw_latent_shape=self.raw_shape,
            patch_size=(1,2,2),VSA_sparsity=.9,prefix_segments=self.prefix,
            device=device,exempt=True,dense_layers=(),tile_size=64)
        self.steps += 1

    def verify(self):
        if (self.steps < 1 or self.calls != [self.steps]*self.blocks or
                self.mask_calls != self.steps*self.blocks or self.kernel_calls != self.steps*self.blocks):
            raise RuntimeError(f'Incomplete VSA forwards: steps={self.steps}, calls={self.calls}, '
                               f'masks={self.mask_calls}, kernels={self.kernel_calls}')
        return {'backend':'FastVideo H3 VSA tile64 Triton', 'world_size':self.world,
                'multi_gpu_scope':'vLLM-Omni SeqAllToAll4D attention Ulysses; other H3 layers replicated',
                'steps':self.steps,'layer_calls':list(self.calls),'mask_calls':self.mask_calls,
                'sparse_kernel_calls':self.kernel_calls,'sparsity':.9,
                'fused_rope_calls':self.fused_rope_calls,
                'prefix_segments':list(self.prefix),'video_grid':list(self.video_grid)}


class _Processor:
    def __init__(self,index,audit):
        self.index,self.audit=index,audit
        self.impl=audit.native.MiniMaxH3VSAImpl(num_heads=56//audit.world,head_size=128,
            causal=False,softmax_scale=128**-.5,prefix=f'transformer_blocks.{index}.attn')

    def __call__(self,attn,hidden_states,rotary_emb=None,attention_mask=None):
        import torch
        import torch.distributed as dist
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        if attention_mask is not None or rotary_emb is None or self.audit.metadata is None:
            raise RuntimeError('VSA requires packed rotary embeddings and no external mask')
        q=attn.norm_q(attn.to_q(hidden_states).unflatten(-1,(attn.heads,-1)))
        k=attn.norm_k(attn.to_k(hidden_states).unflatten(-1,(attn.heads,-1)))
        v=attn.to_v(hidden_states).unflatten(-1,(attn.heads,-1))
        rotated = try_rope_pair(q, k, *rotary_emb)
        if rotated is None:
            q, k = (_apply_rotary_emb(item, *rotary_emb) for item in (q, k))
        else:
            q, k = rotated
            del rotated  # Do not pin the full Q/K pair during the subsequent all-to-all.
            self.audit.fused_rope_calls += 1
        g=attn.to_gate_compress(hidden_states).unflatten(-1,(attn.heads,-1))
        world=self.audit.world
        if world>1:
            seq=q.shape[1]; pad=(-seq)%world; rank=dist.get_rank()
            def exchange(t):
                if pad: t=torch.cat((t,torch.zeros_like(t[:,:1]).expand(-1,pad,-1,-1)),dim=1)
                n=t.shape[1]//world
                return _to_full_sequence(t[:,rank*n:(rank+1)*n].contiguous(),world)[:,:seq].contiguous()
            q,k,v,g=map(exchange,(q,k,v,g))
        tiled=self.impl.preprocess_qkv(torch.cat((q,k,v,g),dim=0),self.audit.metadata)
        q,k,v,g=tiled.chunk(4,dim=0)
        output=self.impl.postprocess_output(self.impl.forward(q,k,v,g,self.audit.metadata),self.audit.metadata)
        if world>1:
            if pad: output=torch.cat((output,torch.zeros_like(output[:,:1]).expand(-1,pad,-1,-1)),dim=1)
            output=_to_full_heads(output,world)[:,:seq].contiguous()
        self.audit.calls[self.index]+=1
        return attn.to_out[1](attn.to_out[0](output.flatten(2,3).type_as(q)))


def install_vsa(model, frames, video_grid, prefix, device, world_size):
    """Install native FastVideo VSA; caller must install FastH3 gates first.

    ``video_grid`` is (T,H,W) after patchification, ``prefix`` is (text,audio)
    token count. For multi-GPU every NCCL rank calls this with identical
    replicated model inputs. This route has not been validated on a target GPU.
    """
    import torch
    import torch.distributed as dist
    if int(frames)<=0 or len(video_grid)!=3 or any(int(x)<=0 for x in video_grid):
        raise ValueError('Invalid frame count/video grid')
    if len(prefix)!=2 or any(int(x)<0 for x in prefix):
        raise ValueError('prefix must contain text and audio token counts')
    world=int(world_size)
    if world not in SUPPORTED_DEVICE_COUNTS:
        raise ValueError('CUDA H3 VSA supports 1, 2, 4, or 8 ranks')
    if torch.device(device).type != 'cuda':
        raise ValueError('CUDA VSA requires a CUDA device')
    if world>1 and (not dist.is_initialized() or dist.get_world_size()!=world or dist.get_backend()!='nccl'):
        raise RuntimeError('Initialize NCCL with the requested world size before VSA')
    if world>1:
        _vllm_all_to_all()
    blocks=list(model.transformer_blocks)
    if len(blocks) not in (40,50):
        raise ValueError('Expected the 40- or 50-block H3 model')
    for block in blocks:
        if tuple(block.attn.to_gate_compress.weight.shape)!=(7168,5376):
            raise RuntimeError('Every block must contain the published VSA gate')
    native=_native()
    raw=(int(video_grid[0]),int(video_grid[1])*2,int(video_grid[2])*2)
    audit=_Audit(native,len(blocks),raw,video_grid,prefix,world)
    model.register_forward_pre_hook(audit.begin,with_kwargs=True)
    for i,block in enumerate(blocks): block.attn.set_processor(_Processor(i,audit))
    return audit
