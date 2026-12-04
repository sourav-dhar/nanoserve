"""The Qwen3 forward pass over the paged KV cache.

``Qwen3ForCausalLM`` holds the checkpoint as a flat ``dict[str, Tensor]`` with the
checkpoint's own key names and calls the functions of ``nanoserve.model.layers`` on it. It
is a plain class and not an ``nn.Module``: there is nothing to train, and a forward that
reads top to bottom is the point.

A Qwen3 layer is: input RMSNorm; q, k, v projections; **QK-Norm** (an RMSNorm over
``head_dim``, applied per head to q and k, before RoPE); RoPE; paged attention; the output
projection and a residual; post-attention RMSNorm; a SwiGLU MLP and a residual. There is no
embedding scaling, and the attention scale is ``head_dim ** -0.5``. Every size comes from
the checkpoint's config, which is why ``head_dim`` is not ``hidden_size // num_heads``.

The language-model head follows ``tie_word_embeddings`` (the config decides, never the
presence of a key): tied models project with the embedding matrix, untied ones need their
own ``lm_head.weight``.
"""

from __future__ import annotations

import torch

from nanoserve.attention import AttentionMetadata, paged_attention_reference
from nanoserve.kv import KVCache
from nanoserve.model.layers import (
    _ACCEPTED_INTEGER_DTYPES,
    _is_integer_dtype,
    apply_rope,
    build_rope_cache,
    linear,
    rms_norm,
    swiglu_mlp,
)
from nanoserve.model.loader import ModelConfig

_BACKENDS = ("reference", "triton")
_MAX_PROBLEMS_SHOWN = 5

_LAYER_KEYS = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def _check_attention_backend(attention_backend: str) -> None:
    """Raise for any backend but ``"reference"``; ``build_model`` calls it before loading."""
    if attention_backend == "triton":
        raise NotImplementedError(
            "the Triton attention backend arrives in S10; use attention_backend='reference'"
        )
    if attention_backend not in _BACKENDS:
        raise ValueError(f"unknown attention_backend {attention_backend!r}; expected 'reference'")


def _expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Every weight the model needs (except the head of an untied model) and its shape."""
    hidden, inter, d = config.hidden_size, config.intermediate_size, config.head_dim
    q_width = config.num_attention_heads * d
    kv_width = config.num_key_value_heads * d
    layer_shapes = {
        "input_layernorm.weight": (hidden,),
        "self_attn.q_proj.weight": (q_width, hidden),
        "self_attn.k_proj.weight": (kv_width, hidden),
        "self_attn.v_proj.weight": (kv_width, hidden),
        "self_attn.o_proj.weight": (hidden, q_width),
        "self_attn.q_norm.weight": (d,),
        "self_attn.k_norm.weight": (d,),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.gate_proj.weight": (inter, hidden),
        "mlp.up_proj.weight": (inter, hidden),
        "mlp.down_proj.weight": (hidden, inter),
    }
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    for layer in range(config.num_hidden_layers):
        for key in _LAYER_KEYS:
            shapes[f"model.layers.{layer}.{key}"] = layer_shapes[key]
    return shapes


class Qwen3ForCausalLM:
    """A from-scratch Qwen3 that reads and writes the paged KV cache.

    ``weights`` maps the checkpoint's key names to tensors already on ``device`` in
    ``dtype``: ``model.embed_tokens.weight``, ``model.norm.weight``, an optional
    ``lm_head.weight``, and per layer ``model.layers.{i}.`` followed by
    ``input_layernorm.weight``, ``self_attn.{q,k,v,o}_proj.weight``,
    ``self_attn.{q,k}_norm.weight``, ``post_attention_layernorm.weight`` and
    ``mlp.{gate,up,down}_proj.weight``.

    The constructor checks the weights against the config before anything runs. A missing
    key, a wrong shape, or a tensor on another device type or in another dtype raises
    ``ValueError`` listing the first few problems. The head follows
    ``config.tie_word_embeddings``:

    - untied: ``lm_head.weight`` is required;
    - tied: it is absent and the embedding matrix is the head, or it is present and equal
      to the embeddings (the published Qwen3-0.6B ships such a copy), in which case it is
      left out of ``self.weights``, or it differs, which raises, because the config and the
      checkpoint then disagree about the head.

    ``self.weights`` is a shallow copy: the caller's dict is never changed.

    ``attention_backend`` is ``"reference"``, the plain-PyTorch paged attention.
    ``"triton"`` is reserved for S10 and raises ``NotImplementedError``; anything else
    raises ``ValueError``.
    """

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config: ModelConfig,
        device: str,
        dtype: torch.dtype,
        attention_backend: str = "reference",
    ) -> None:
        _check_attention_backend(attention_backend)
        self.config = config
        self.device = device
        self.dtype = dtype
        self.attention_backend = attention_backend
        self.scale = config.head_dim**-0.5
        self.weights = self._checked_weights(weights)

    def _checked_weights(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        config = self.config
        shapes = _expected_shapes(config)
        if not config.tie_word_embeddings:
            shapes["lm_head.weight"] = (config.vocab_size, config.hidden_size)

        device_type = torch.device(self.device).type
        problems: list[str] = []
        for key, shape in shapes.items():
            tensor = weights.get(key)
            if tensor is None:
                reason = "is missing"
                if key == "lm_head.weight":
                    reason += " (tie_word_embeddings is false, so the head needs its own weight)"
                problems.append(f"{key} {reason}")
            elif tuple(tensor.shape) != shape:
                problems.append(f"{key} has shape {tuple(tensor.shape)}, expected {shape}")
            elif tensor.dtype != self.dtype:
                problems.append(
                    f"{key} has dtype {tensor.dtype}, but the model dtype is {self.dtype}"
                )
            elif tensor.device.type != device_type:
                problems.append(
                    f"{key} is on {tensor.device.type}, but the model is on {device_type}"
                )
        # Weight keys the model does not use (a bias under attention_bias false, layers past
        # num_hidden_layers, ...) are ignored on purpose, as transformers ignores them too;
        # they stay in self.weights and nothing reads them.
        if problems:
            total = len(problems)
            shown = "; ".join(problems[:_MAX_PROBLEMS_SHOWN])
            counted = f"{_MAX_PROBLEMS_SHOWN} of {total}" if total > _MAX_PROBLEMS_SHOWN else total
            raise ValueError(f"invalid Qwen3 weights (first {counted} problems): {shown}")

        checked = dict(weights)
        if config.tie_word_embeddings and "lm_head.weight" in checked:
            head = checked.pop("lm_head.weight")
            embedding = checked["model.embed_tokens.weight"]
            # torch.equal raises RuntimeError on mismatched devices, so compare metadata first.
            if (
                head.device.type != embedding.device.type
                or head.dtype != embedding.dtype
                or head.shape != embedding.shape
            ):
                raise ValueError(
                    "tie_word_embeddings is true and lm_head.weight is present, but it is "
                    f"{tuple(head.shape)} {head.dtype} on {head.device.type} while the embedding "
                    f"matrix is {tuple(embedding.shape)} {embedding.dtype} on "
                    f"{embedding.device.type}: the config and the checkpoint disagree about "
                    "the head"
                )
            if not torch.equal(head, embedding):
                raise ValueError(
                    "tie_word_embeddings is true but lm_head.weight differs from the embedding "
                    "matrix: the config and the checkpoint disagree about the head"
                )
        return checked

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    @property
    def num_kv_heads(self) -> int:
        return self.config.num_key_value_heads

    @property
    def num_query_heads(self) -> int:
        return self.config.num_attention_heads

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    def _check_forward_inputs(
        self, input_ids: torch.Tensor, positions: torch.Tensor, kv_cache: KVCache
    ) -> None:
        """Raise ``ValueError`` before anything is written; reads tensor metadata only."""
        device_type = torch.device(self.device).type
        for name, tensor in (("input_ids", input_ids), ("positions", positions)):
            if tensor.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
            if name == "input_ids" and tensor.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"input_ids must be an int32 or int64 tensor (the embedding lookup takes "
                    f"no other), got dtype {tensor.dtype}"
                )
            if not _is_integer_dtype(tensor.dtype):
                raise ValueError(
                    f"{name} must be an integer tensor ({_ACCEPTED_INTEGER_DTYPES}), "
                    f"got dtype {tensor.dtype}"
                )
            if tensor.device.type != device_type:
                raise ValueError(
                    f"{name} are on {tensor.device.type} but model is on {device_type}"
                )
        if input_ids.shape[0] != positions.shape[0]:
            raise ValueError(
                "input_ids and positions must have the same length, got "
                f"{input_ids.shape[0]} and {positions.shape[0]}"
            )
        if input_ids.shape[0] == 0:
            raise ValueError("the batch must hold at least one token, got none")

        if kv_cache.num_layers != self.num_layers:
            raise ValueError(
                f"cache has {kv_cache.num_layers} layers but model has {self.num_layers} layers"
            )
        if kv_cache.num_kv_heads != self.num_kv_heads:
            raise ValueError(
                f"cache has {kv_cache.num_kv_heads} KV heads but model has "
                f"{self.num_kv_heads} KV heads"
            )
        if kv_cache.head_dim != self.head_dim:
            raise ValueError(
                f"cache has head_dim {kv_cache.head_dim} but model has head_dim {self.head_dim}"
            )
        if kv_cache.dtype != self.dtype:
            raise ValueError(f"cache dtype is {kv_cache.dtype} but model dtype is {self.dtype}")
        pool_device = kv_cache.k_cache[0].device.type
        if pool_device != device_type:
            raise ValueError(f"cache is on {pool_device} but model is on {device_type}")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache,
        meta: AttentionMetadata,
        block_tables: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run every layer over a flat batch and return the last layer's hidden states.

        ``input_ids`` (int32 or int64) and ``positions`` (any integer dtype) are 1-D tensors of
        the same non-zero length ``T`` on the model's device type, ``T`` being the sum of
        ``meta.query_lens``. Each token's key and value are written into ``kv_cache`` at
        ``meta.slot_mapping`` and attention reads each sequence's whole context through
        ``meta.context_slots`` (see ``AttentionMetadata`` for how the two must agree). Returns
        ``(T, hidden_size)``, in the model's dtype and not final-normed: pass it to
        ``compute_logits``.

        ``block_tables`` and ``seq_lens`` are the interface of the kernel backends. The
        reference backend ignores them.

        Raises ``ValueError``, before anything is written, for ids or positions that are
        not 1-D integer tensors (ids: int32 or int64) of equal non-zero length on the model's
        device type, and for a pool whose layer count differs from the model's (too many fails
        as well as too few), or whose KV head count, ``head_dim``, dtype, or device type
        differs. Only tensor metadata and Python values are read, so no check synchronizes
        with the device. The values in ``positions`` and ``meta.slot_mapping`` are not checked:
        a position past what the weights were trained for gives a meaningless result, and
        a slot outside the pool can fail during the write and leave it partly written.
        """
        self._check_forward_inputs(input_ids, positions, kv_cache)
        config = self.config
        w = self.weights
        num_tokens = input_ids.shape[0]
        hq, hkv, d = self.num_query_heads, self.num_kv_heads, self.head_dim

        x = torch.nn.functional.embedding(input_ids, w["model.embed_tokens.weight"])
        cos, sin = build_rope_cache(positions, d, config.rope_theta, self.dtype)

        for layer in range(self.num_layers):
            p = f"model.layers.{layer}."
            h = rms_norm(x, w[p + "input_layernorm.weight"], config.rms_norm_eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"]).view(num_tokens, hq, d)
            k = linear(h, w[p + "self_attn.k_proj.weight"]).view(num_tokens, hkv, d)
            v = linear(h, w[p + "self_attn.v_proj.weight"]).view(num_tokens, hkv, d)
            q = rms_norm(q, w[p + "self_attn.q_norm.weight"], config.rms_norm_eps)
            k = rms_norm(k, w[p + "self_attn.k_norm.weight"], config.rms_norm_eps)
            q, k = apply_rope(q, k, cos, sin)

            attn = paged_attention_reference(q, k, v, kv_cache, layer, meta, self.scale)
            x = x + linear(attn.reshape(num_tokens, hq * d), w[p + "self_attn.o_proj.weight"])

            h = rms_norm(x, w[p + "post_attention_layernorm.weight"], config.rms_norm_eps)
            x = x + swiglu_mlp(
                h,
                w[p + "mlp.gate_proj.weight"],
                w[p + "mlp.up_proj.weight"],
                w[p + "mlp.down_proj.weight"],
            )
        return x

    def compute_logits(self, hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Vocabulary logits for the rows ``indices`` of ``hidden``, in the order given.

        ``hidden`` is the output of ``forward``. The selected rows go through the final
        RMSNorm and the head (the embedding matrix for a tied model). Returns
        ``(len(indices), vocab_size)`` in the model's dtype. Only the rows asked for are
        projected, so a prefill never builds logits for every prompt token. ``indices``
        is a 1-D int64 tensor on the model's device and is not range-checked.
        """
        rows = hidden.index_select(0, indices)
        rows = rms_norm(rows, self.weights["model.norm.weight"], self.config.rms_norm_eps)
        head = self.weights.get("lm_head.weight", self.weights["model.embed_tokens.weight"])
        return linear(rows, head)
