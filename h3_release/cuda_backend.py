"""Native CUDA VSA and SOL attention entry points.

Multi-rank H3 uses stock vLLM-Omni SeqAllToAll4D around FastVideo VSA;
multi-rank LTX uses the official LTX sequence-parallel primitives. This is a
lower-level integration, not a claim that an unmodified vLLM server can load
these checkpoints. Target-GPU runtime validation is still required.
"""
from .cuda.vsa import install_vsa
from .cuda.sol import build_ltx

__all__=['install_vsa','build_ltx']
