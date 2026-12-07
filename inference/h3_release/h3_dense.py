"""The original dense attention recipe for the 40-block G200 student."""


class DenseCalls:
    def __init__(self, model, device, steps):
        import torch.nn.functional as functional
        from diffusers.models.transformers import transformer_minimax_h3 as native

        self.layer = None
        self.counts = [0] * len(model.transformer_blocks)
        self.steps = steps

        def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
            if dropout_p or is_causal or attn_mask is not None:
                raise ValueError("G200 T2VA expects unmasked bidirectional dense attention")
            scale = kwargs.get("scale") or q.shape[-1] ** -0.5
            if device.type == "npu":
                import torch_npu

                result = torch_npu.npu_fusion_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                         q.shape[2], "BSND", scale=scale, keep_prob=1.0, sparse_mode=0)[0]
            else:
                result = functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                                 v.transpose(1, 2), scale=scale).transpose(1, 2)
            if self.layer is not None:
                self.counts[self.layer] += 1
            return result

        def begin(index, *_args):
            self.layer = index

        def finish(*_args):
            self.layer = None

        from functools import partial

        native.dispatch_attention_fn = attention
        for index, block in enumerate(model.transformer_blocks):
            block.register_forward_pre_hook(partial(begin, index))
            block.register_forward_hook(finish, always_call=True)

    def verify(self):
        if self.counts != [self.steps] * len(self.counts):
            raise RuntimeError(f"Expected one dense attention call in every G200 block and step: {self.counts}")
        return {"backend": "dense", "block_calls": self.counts}
