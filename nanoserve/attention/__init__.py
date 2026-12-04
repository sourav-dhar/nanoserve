"""Attention over the paged KV cache.

The reference implementation is plain PyTorch and runs on every device. It is the
path the model forward is intended to call, and the one a faster kernel is to be
checked against.
"""

from nanoserve.attention.paged_attention import AttentionMetadata, paged_attention_reference

__all__ = ["AttentionMetadata", "paged_attention_reference"]
