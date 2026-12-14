"""CPU-only contracts; no claim of actual CUDA/NCCL kernel execution."""
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

from h3_release.cuda.sol import SolController
from h3_release.cuda.vsa import _to_full_heads, _to_full_sequence, _vllm_all_to_all


class Array:
    def __init__(self, arr): self.a=np.asarray(arr)
    @property
    def shape(self): return self.a.shape
    def reshape(self,*shape): return Array(self.a.reshape(*shape))
    def permute(self,*dims): return Array(self.a.transpose(dims))
    def contiguous(self): return Array(np.ascontiguousarray(self.a))


class Collectives:
    def __init__(self,world):
        self.world=world; self.local=threading.local(); self.barrier=threading.Barrier(world)
        self.inputs=[None]*world
    def all_to_all_single(self,dst,src):
        rank=self.local.rank; self.inputs[rank]=src.a.copy();self.barrier.wait()
        dst.a[...] = np.stack([self.inputs[i][rank] for i in range(self.world)])
        self.barrier.wait()
    def all_gather(self,dest,src):
        rank=self.local.rank;self.inputs[rank]=src.a.copy();self.barrier.wait()
        for i in range(self.world):dest[i].a[...] = self.inputs[i]
        self.barrier.wait()


class FakeTensor:
    def __init__(self,shape):
        self.shape=tuple(shape);self.ndim=len(shape)
        self.device=types.SimpleNamespace(type='cuda');self.dtype='bf16'
    def reshape(self,*shape): return FakeTensor(shape)
    def contiguous(self): return self


class Attention:
    def __init__(self): self.attention_function=lambda q,k,v,heads:q
class Block:
    def __init__(self): self.attn1=Attention()


class CudaContracts(unittest.TestCase):
    def test_missing_vllm_collective_fails_closed(self):
        with patch.dict(sys.modules,{'vllm_omni':None}):
            with self.assertRaisesRegex(RuntimeError,'requires vLLM-Omni'):
                _vllm_all_to_all()

    def test_real_ulysses_layout_roundtrip_simulated_collective(self):
        for world in (2,4,8):
            b,s,h,d=2,23,56,3
            raw=np.arange(b*s*h*d).reshape(b,s,h,d)
            padded=np.pad(raw,((0,0),(0,(-s)%world),(0,0),(0,0)))
            coll=Collectives(world)
            torch=types.ModuleType('torch')
            dist=types.ModuleType('torch.distributed')
            torch.empty_like=lambda t:Array(np.empty_like(t.a))
            torch.cat=lambda xs,dim:Array(np.concatenate([x.a for x in xs],axis=dim))
            dist.all_to_all_single=coll.all_to_all_single
            dist.all_gather=coll.all_gather
            group=object();dist.group=types.SimpleNamespace(WORLD=group)
            torch.distributed=dist
            outputs=[None]*world;shards=[None]*world;errors=[]
            calls=[]
            class SeqAllToAll4D:
                @staticmethod
                def forward(ctx,group,input,scatter_idx,gather_idx,use_sync=False): pass
                @staticmethod
                def apply(actual_group, tensor, scatter, gather, sync):
                    if actual_group is not group or sync is not False:
                        raise AssertionError('Wrong vLLM process group/sync setting')
                    calls.append((scatter,gather))
                    batch,tokens,heads,width=tensor.shape
                    if (scatter,gather)==(2,1):
                        src=tensor.reshape(batch,tokens,world,heads//world,width).permute(2,0,1,3,4).contiguous()
                        dst=torch.empty_like(src);dist.all_to_all_single(dst,src)
                        return dst.permute(1,0,2,3,4).reshape(batch,world*tokens,heads//world,width).contiguous()
                    if (scatter,gather)==(1,2):
                        n=tokens//world
                        src=tensor.reshape(batch,world,n,heads,width).permute(1,0,2,3,4).contiguous()
                        dst=torch.empty_like(src);dist.all_to_all_single(dst,src)
                        return dst.permute(1,2,0,3,4).reshape(batch,n,world*heads,width).contiguous()
                    raise AssertionError('Wrong vLLM Ulysses axes')
            vllm=types.ModuleType('vllm_omni');vllm.__path__=[]
            diffusion=types.ModuleType('vllm_omni.diffusion');diffusion.__path__=[]
            distributed=types.ModuleType('vllm_omni.diffusion.distributed');distributed.__path__=[]
            comm=types.ModuleType('vllm_omni.diffusion.distributed.comm');comm.SeqAllToAll4D=SeqAllToAll4D
            def run(rank):
                try:
                    coll.local.rank=rank
                    local_tokens=padded.shape[1]//world
                    chunk=Array(padded[:,rank*local_tokens:(rank+1)*local_tokens])
                    local=_to_full_sequence(chunk,world)
                    shards[rank]=local.a[:,:s].copy()
                    outputs[rank]=_to_full_heads(local,world).a[:,:s]
                except BaseException as e: errors.append(e);coll.barrier.abort()
            modules={'torch':torch,'torch.distributed':dist,'vllm_omni':vllm,
                     'vllm_omni.diffusion':diffusion,'vllm_omni.diffusion.distributed':distributed,
                     'vllm_omni.diffusion.distributed.comm':comm}
            with patch.dict(sys.modules,modules):
                threads=[threading.Thread(target=run,args=(i,)) for i in range(world)]
                for t in threads:t.start()
                for t in threads:t.join(timeout=5)
            self.assertFalse(errors,errors)
            self.assertFalse(any(t.is_alive() for t in threads))
            self.assertEqual(calls.count((2,1)),world)
            self.assertEqual(calls.count((1,2)),world)
            for i in range(world):
                np.testing.assert_array_equal(outputs[i],raw)
                np.testing.assert_array_equal(shards[i],raw[:,:,i*(h//world):(i+1)*(h//world)])

    def test_sol_counts_steps_and_restores_original(self):
        blocks=[Block() for _ in range(48)]
        model=types.SimpleNamespace(transformer_blocks=blocks)
        count=[]
        def kernel(q,k,v,tau,thresh_type):
            count.append((tau,thresh_type));return q
        ctrl=SolController(model,kernel,1)
        torch=types.ModuleType('torch');torch.bfloat16='bf16'
        q=FakeTensor((1,16,32*128))
        with patch.dict(sys.modules,{'torch':torch}):
            for i,tau in enumerate((1.,1.25,1.5)):
                ctrl.set_step(i,tau)
                for block in blocks:block.attn1.attention_function(q,q,q,32)
            report=ctrl.verify()
        self.assertEqual(report['sol_calls'],141)
        self.assertEqual(len(count),141)
        self.assertEqual([count[i*47][0] for i in range(3)],[1.,1.25,1.5])
        ctrl.close()
        self.assertIs(blocks[1].attn1.attention_function(q,q,q,32),q)

    def test_sol_rejects_reordered_or_wrong_tau(self):
        model=types.SimpleNamespace(transformer_blocks=[Block() for _ in range(48)])
        ctrl=SolController(model,lambda *a,**k:None,1)
        with self.assertRaises(ValueError):ctrl.set_step(0,1.25)
        with self.assertRaises(RuntimeError):ctrl.set_step(1,1.25)
        with self.assertRaises(RuntimeError):ctrl.verify()
        ctrl.close()

    def test_multi_rank_uses_inner_wrapper_and_preserves_outer_collective(self):
        class Outer:
            def __init__(self, world):
                self.world=world
                self.original_attention=lambda q,k,v,heads:q
            def __call__(self,q,k,v,heads):
                full_tokens=q.shape[1]*self.world
                full_sequence=FakeTensor((q.shape[0],full_tokens,q.shape[2]//self.world))
                out=self.original_attention(q=full_sequence,k=full_sequence,v=full_sequence,heads=heads//self.world)
                return out.reshape(*q.shape)

        torch=types.ModuleType('torch');torch.bfloat16='bf16'
        with patch.dict(sys.modules,{'torch':torch}):
            for world in (2,4,8):
                for tokens in (16128,44352):
                    with self.subTest(world=world,tokens=tokens):
                        blocks=[Block() for _ in range(48)]
                        for block in blocks:
                            block.attn1.attention_function=Outer(world)
                        outers=[b.attn1.attention_function for b in blocks]
                        shapes=[]

                        def kernel(q,k,v,**kwargs):
                            shapes.append(q.shape)
                            return q

                        ctrl=SolController(types.SimpleNamespace(transformer_blocks=blocks),kernel,world)
                        q=FakeTensor((1,tokens//world,32*128))
                        for i,tau in enumerate((1.,1.25,1.5)):
                            ctrl.set_step(i,tau)
                            for block in blocks:
                                result=block.attn1.attention_function(q,q,q,32)
                                self.assertEqual(result.shape,q.shape)
                        report=ctrl.verify()
                        self.assertEqual(report['parallel_route'],'native LTX sequence parallel')
                        self.assertEqual(report['world_size'],world)
                        self.assertEqual(shapes,[(1,tokens,32//world,128)]*141)
                        self.assertTrue(all(b.attn1.attention_function is outer for b,outer in zip(blocks,outers)))
                        ctrl.close()

    def test_multi_rank_sol_restores_preexisting_wrappers_on_install_failure(self):
        blocks=[Block() for _ in range(48)]
        for block in blocks:
            block.attn1.attention_function=types.SimpleNamespace(original_attention=lambda q,k,v,heads:q)
        previous=blocks[0].attn1.attention_function.original_attention
        blocks[8].attn1.attention_function=object()
        with self.assertRaises(RuntimeError):
            SolController(types.SimpleNamespace(transformer_blocks=blocks),lambda *a,**k:None,8)
        self.assertIs(blocks[0].attn1.attention_function.original_attention,previous)

    def test_streaming_controller_teardown_once(self):
        blocks=[Block() for _ in range(48)]
        streaming=types.SimpleNamespace(transformer_blocks=blocks)
        model=types.SimpleNamespace(velocity_model=streaming)
        calls=[]
        ctrl=SolController(model,lambda *a,**k:None,1,offload='cpu',teardown=lambda:calls.append(1))
        ctrl.close();ctrl.close()
        self.assertEqual(calls,[1])


if __name__=='__main__':unittest.main()
