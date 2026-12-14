"""Request-local layer scheduling, leaving the original Torch modules and hooks intact."""
from contextlib import contextmanager, nullcontext


def _walk(queue, stage, count, run):
    # No tensor or Python object crosses the synchronous scheduler ABI.
    cursor = 0

    def dispatch(index):
        nonlocal cursor
        if index != cursor or index >= count:
            raise RuntimeError(f"Unexpected {stage} block {index}, expected {cursor}/{count}")
        run(index)
        cursor += 1

    queue.blocks(stage, count, dispatch)
    if cursor != count:
        raise RuntimeError(f"Incomplete {stage} forward: {cursor}/{count} blocks")


def _h3_stack(queue, blocks, ops):
    def forward(hidden_states, *args, **kwargs):
        def run(index):
            nonlocal hidden_states
            hidden_states = blocks[index](hidden_states, *args, **kwargs)

        scope = ops.h3_stack(blocks, hidden_states, args[1]) if ops else nullcontext()
        with scope:
            _walk(queue, "h3", len(blocks), run)
        return hidden_states

    # Diffusers iterates this attribute once. The real ModuleList remains
    # registered on the model and the original block.__call__ runs every hook.
    return (forward,)


class _LTXBlockView:
    """Run LTX's own AV loop body once, retaining the global perturbation index."""

    def __init__(self, core, index):
        self.core = core
        self.index = index
        self.transformer_blocks = (core.transformer_blocks[index],)

    def __getattr__(self, name):
        return getattr(self.core, name)

    def block_input_processor(self, args, perturbations, block_idx, *rest, **kwargs):
        # enumerate() sees one block at local index zero. Both the audio and
        # video processors must receive the index in the original 48-block stack.
        if block_idx != 0:
            raise RuntimeError("Unexpected LTX block view index")
        return self.core.block_input_processor(args, perturbations, self.index, *rest, **kwargs)


def _ltx_stack(queue, core):
    loop = core._process_transformer_blocks.__func__

    def forward(video, audio, perturbations):
        def run(index):
            nonlocal video, audio
            video, audio = loop(_LTXBlockView(core, index), video, audio, perturbations)

        _walk(queue, "ltx", len(core.transformer_blocks), run)
        return video, audio

    return forward


@contextmanager
def scheduled_blocks(engine, stage, model):
    queue = getattr(engine, "npu_queue", None)
    if queue is None:
        yield
        return
    ops = getattr(engine, "bf16_ops", None)
    if stage == "h3":
        owner, name = model, "transformer_blocks"
        adapter = _h3_stack(queue, owner.transformer_blocks, ops)
    elif stage == "ltx":
        owner, name = model.velocity_model, "_process_transformer_blocks"
        adapter = _ltx_stack(queue, owner)
    else:
        raise ValueError(f"Unknown block stack {stage}")

    # Shadow only this resident instance's lookup during the forward. Using
    # Module.__setattr__ here would replace the registered H3 submodules.
    namespace = vars(owner)
    missing = object()
    previous = namespace.get(name, missing)
    scope = ops.forward(stage, owner.transformer_blocks) if ops else nullcontext()
    try:
        namespace[name] = adapter
        with scope:
            yield
    finally:
        if previous is missing:
            namespace.pop(name, None)
        else:
            namespace[name] = previous
