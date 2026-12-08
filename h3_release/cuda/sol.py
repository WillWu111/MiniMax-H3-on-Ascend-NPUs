"""LTX-2.5 Stage 2 with the original three-step CUDA Triton SOL policy.

The single-rank route patches native LTX self-attention. The multi-rank route
uses LTX's SequenceParallelBuilder/AttentionManager and patches only each
All2AllAttention's inner callable. Audio and cross-attention are untouched.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

from ..profiles import SOL_TAUS, SUPPORTED_DEVICE_COUNTS

VIDEO_HEADS, HEAD_DIM = 32, 128


def _blocks(model):
    seen=set()
    for _ in range(5):
        if id(model) in seen: break
        seen.add(id(model))
        blocks=getattr(model,'transformer_blocks',None)
        if blocks is not None: return list(blocks)
        if hasattr(model,'velocity_model'): model=model.velocity_model
        elif hasattr(model,'model'): model=model.model
        else: break
    raise TypeError('Cannot locate native LTX transformer blocks')


def _triton_sol(sol_root):
    if sol_root is not None:
        root=Path(sol_root).expanduser().resolve(strict=True)
        if (root/'sol_attn'/'__init__.py').is_file(): parent=root
        elif root.name=='sol_attn' and (root/'__init__.py').is_file(): parent=root.parent
        elif (root/'techniques'/'sparse_backends'/'sol_attn'/'__init__.py').is_file():
            parent=root/'techniques'/'sparse_backends'
        else: raise RuntimeError('sol_root must contain the original sol_attn package')
        loaded=sys.modules.get('sol_attn')
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to((parent/'sol_attn').resolve()):
            raise RuntimeError('A different sol_attn package is already imported')
        sys.path.insert(0,str(parent))
    try:
        # The reference Triton implementation is selected explicitly; no dense
        # fallback and no architecture-dependent replacement kernel.
        return importlib.import_module('sol_attn.triton_ref').sol_attn
    except (ImportError,AttributeError) as exc:
        raise RuntimeError('Install original SOL-Attn with its Triton backend or set sol_root') from exc


class SolController:
    def __init__(self, model, kernel, world_size, offload='none', teardown=None):
        self.kernel,self.world_size=kernel,int(world_size)
        if self.world_size not in SUPPORTED_DEVICE_COUNTS:
            raise ValueError('CUDA SOL supports 1, 2, 4, or 8 ranks')
        self.offload,self._teardown=offload,None
        self.step=None
        self.layers=[]
        self.completed={0:[],1:[],2:[]}
        self.saved=[]
        blocks=_blocks(model)
        if len(blocks)!=48: raise ValueError('Original LTX-2.5 requires 48 Transformer blocks')
        try:
            for i,block in enumerate(blocks):
                attn=getattr(block,'_orig_mod',block).attn1
                outer=attn.attention_function
                if self.world_size>1:
                    if not hasattr(outer,'original_attention'):
                        raise RuntimeError('Multi-GPU LTX requires official all-to-all attention wrapper')
                    obj,attr=outer,'original_attention'
                else:
                    obj,attr=attn,'attention_function'
                original=getattr(obj,attr)
                if not callable(original): raise TypeError('Original LTX attention is not callable')
                self.saved.append((obj,attr,original))
                setattr(obj,attr,self._wrap(i,original))
        except BaseException:
            self.close()
            raise
        self._teardown=teardown

    def _wrap(self,index,original):
        def attention(q,k,v,heads):
            import torch
            step=self.step
            if step not in self.completed:
                raise RuntimeError('Call set_step before each native LTX forward')
            if heads != VIDEO_HEADS // self.world_size:
                raise RuntimeError('The LTX attention wrapper returned the wrong local head count')
            seen=self.completed[step]
            if len(seen)!=index:
                raise RuntimeError(f'Unexpected SOL layer order: expected {len(seen)}, got {index}')
            if index==0:
                out=original(q,k,v,heads)
            else:
                if q.ndim!=3 or k.shape!=q.shape or v.shape!=q.shape or q.shape[-1] != heads*HEAD_DIM:
                    raise RuntimeError('SOL requires native equal-shape LTX video self-attention Q/K/V')
                if q.device.type!='cuda' or q.dtype!=torch.bfloat16 or k.dtype!=q.dtype or v.dtype!=q.dtype:
                    raise RuntimeError('Original Triton SOL requires CUDA BF16 Q/K/V')
                b,s,_=q.shape
                q,k,v=(x.reshape(b,s,heads,HEAD_DIM).contiguous() for x in (q,k,v))
                out=self.kernel(q,k,v,tau=SOL_TAUS[step],thresh_type='diag').reshape(b,s,heads*HEAD_DIM)
            seen.append(index)
            return out
        return attention

    def set_step(self,index,tau):
        index=int(index)
        if index not in self.completed or float(tau)!=SOL_TAUS[index]:
            raise ValueError('SOL schedule is tau=(1.0,1.25,1.5) for three steps')
        if index==0 and self.completed[0]:
            if any(self.completed[i]!=list(range(48)) for i in range(3)):
                raise RuntimeError('Previous SOL sample is incomplete')
            self.completed={0:[],1:[],2:[]}
        if self.completed[index]: raise RuntimeError('SOL step may only execute once')
        if index and self.completed[index-1]!=list(range(48)):
            raise RuntimeError('Previous SOL forward did not complete all layers')
        self.step=index

    def verify(self):
        if any(self.completed[i]!=list(range(48)) for i in range(3)):
            raise RuntimeError(f'Incomplete original SOL route: {self.completed}')
        return {'backend':'original SOL-Attn Triton','world_size':self.world_size,
                'taus':list(SOL_TAUS),'dense_layer':0,'sol_layers':list(range(1,48)),
                'forwards':3,'dense_calls':3,'sol_calls':141,
                'weight_offload':self.offload,
                'parallel_route':'native LTX sequence parallel' if self.world_size>1 else 'native LTX single GPU'}

    def close(self):
        for obj,attr,original in self.saved: setattr(obj,attr,original)
        self.saved.clear()
        if self._teardown is not None:
            teardown,self._teardown=self._teardown,None
            teardown()


def build_ltx(transformer_path,lora_path,device,world_size,sol_root=None):
    """Return native joint-audio/video X0Model and explicit SOL controller.

    LTX-2 official loader and 0.8 distilled LoRA are required. Single-rank uses
    official CPU weight streaming by default; H3_LTX_CUDA_OFFLOAD=none opts
    into full residency. Call controller.close() to release streaming buffers.
    For 2, 4, or 8 ranks, initialize NCCL and install compatible ltx-kernels.
    The upstream LTX SequenceParallelBuilder owns all-to-all.
    """
    import torch
    import torch.distributed as dist
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP,LoraPathStrengthAndSDOps
    from ltx_pipelines.utils.blocks import DiffusionStage
    from ltx_pipelines.utils.types import OffloadMode
    target=torch.device(device);world=int(world_size)
    if target.type!='cuda' or world not in SUPPORTED_DEVICE_COUNTS:
        raise ValueError('Expected CUDA and 1, 2, 4, or 8 ranks')
    if world>1 and (not dist.is_initialized() or dist.get_world_size()!=world or dist.get_backend()!='nccl'):
        raise RuntimeError('Initialize NCCL with the requested world size first')
    for p in (transformer_path,lora_path):
        if not Path(p).is_file(): raise FileNotFoundError(p)
    torch.cuda.set_device(target)
    if world>1 and (torch.cuda.device_count()<world or torch.cuda.current_device()!=dist.get_rank()):
        raise RuntimeError('Official LTX All2All requires one node with rank matching visible CUDA index')
    kernel=_triton_sol(sol_root)
    lora=LoraPathStrengthAndSDOps(str(lora_path),.8,LTXV_LORA_COMFY_RENAMING_MAP)
    offload=os.environ.get('H3_LTX_CUDA_OFFLOAD','cpu' if world==1 else 'none').lower()
    if offload not in ('cpu','none') or (world>1 and offload!='none'):
        raise ValueError('CUDA LTX supports offload=cpu/none for one GPU and none for multiple GPUs')
    stage=DiffusionStage.from_checkpoint(str(transformer_path),torch.bfloat16,target,
        loras=(lora,),offload_mode=OffloadMode.CPU if offload=='cpu' else OffloadMode.NONE)
    if world>1:
        from ltx_core.loader.registry import ModelRegistry
        from ltx_core.multigpu.transformer.attention import AttentionManager
        from ltx_pipelines.multigpu.sp_builder import SequenceParallelBuilder
        from ltx_pipelines.multigpu.weight_tracker import TransformerWeightTracker
        cfg=stage._transformer_builder.model_config()['transformer']
        heads,dim=int(cfg['num_attention_heads']),int(cfg['attention_head_dim'])
        if (heads,dim)!=(VIDEO_HEADS,HEAD_DIM):
            raise RuntimeError('Unexpected LTX head geometry for sequence parallel')
        registry=ModelRegistry()
        manager=AttentionManager(max_tokens=65536,num_heads=heads,head_dim=dim,
                                 tensor_dtype=torch.bfloat16,group=dist.group.WORLD)
        stage._transformer_builder=SequenceParallelBuilder(inner=stage._transformer_builder,
            attn_mgr=manager,registry=registry,
            tracker=TransformerWeightTracker(group=dist.group.WORLD,no_lora_swap=True))
    if offload=='cpu':
        from ltx_core.model.transformer.model import X0Model
        streaming=stage._prepared_builder().build(device=target,dtype=torch.bfloat16)
        model=X0Model(streaming).eval().requires_grad_(False)
        try:
            return model,SolController(model,kernel,world,offload='cpu',teardown=streaming.teardown)
        except BaseException:
            streaming.teardown()
            raise
    model=stage._build_transformer(device=target,dtype=torch.bfloat16).requires_grad_(False)
    return model,SolController(model,kernel,world,offload='none')
