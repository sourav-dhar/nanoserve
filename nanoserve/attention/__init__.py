"""Attention over the paged KV cache.

The reference implementation is plain PyTorch and runs on every device. It is the
version the model forward calls and the one the parity tests check against.
"""

from nanoserve.attention.paged_attention import AttentionMetadata, paged_attention_reference

__all__ = ["AttentionMetadata", "paged_attention_reference"]
