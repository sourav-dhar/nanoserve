"""Flatten one scheduler step into the model's tensors and read back the sampling logits.

Continuous batching runs one forward pass over a mix of prefill chunks and decode tokens from
many sequences. ``ModelRunner.execute`` turns the scheduler's decision into the flat batch the
model takes:

- ``input_ids`` and ``positions``: every scheduled token, concatenated across sequences, each
  with its position inside its own sequence;
- ``AttentionMetadata``: each sequence's query length and the physical slots of its whole
  context, with ``slot_mapping`` derived from those slots (``from_context_slots``), so the new
  tokens are written exactly where attention reads them.

It then projects only the last row of each sequence that samples this step to logits (a
whole prefill's logits are never materialised) and packs those sequences' sampling parameters.

It must be called right after ``Scheduler.schedule()``: each running sequence's block table then
already holds ``num_computed_tokens + num_scheduled_tokens`` tokens. It reads the sequences and
never advances one; the engine does that after sampling.
"""

from __future__ import annotations

from collections.abc import Sequence as Seq
from dataclasses import dataclass

import torch

from nanoserve.attention import AttentionMetadata
from nanoserve.engine.sampler import SamplingMetadata, build_sampling_metadata
from nanoserve.kv import KVCache
from nanoserve.model.base import PagedCausalLM
from nanoserve.scheduler import ScheduledSequence, Sequence


@dataclass
class ModelRunnerOutput:
    """What one forward pass hands back: a logits row per sampling sequence, in schedule order.

    ``logits`` is ``(len(sampling_seqs), vocab)`` in the model dtype, with zero rows allowed
    (every scheduled sequence is mid-prompt). ``sampling_metadata`` has one entry per row.
    """

    logits: torch.Tensor
    sampling_seqs: list[Sequence]
    sampling_metadata: SamplingMetadata


class ModelRunner:
    """Runs the model over a scheduled step, on the model's device, against one KV pool."""

    def __init__(self, model: PagedCausalLM, kv_cache: KVCache) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.device = model.device

    def _tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device=self.device)

    def execute(self, scheduled: Seq[ScheduledSequence]) -> ModelRunnerOutput:
        """Run one forward pass for ``scheduled`` and return the logits of the rows that sample.

        Callers must skip this when nothing is scheduled: an empty batch raises ``ValueError``.
        So does an entry whose ``num_tokens`` differs from its sequence's ``num_scheduled_tokens``
        (the scheduler sets both; a disagreement would read the wrong logits row).
        """
        input_ids: list[int] = []
        positions: list[int] = []
        query_lens: list[int] = []
        context_slots: list[torch.Tensor] = []
        logits_rows: list[int] = []  # flat index of the last token of each sampling sequence
        sampling_seqs: list[Sequence] = []

        for item in scheduled:
            seq, chunk = item.seq, item.num_tokens
            if chunk != seq.num_scheduled_tokens:
                raise ValueError(
                    f"{seq.request_id!r} is scheduled for {chunk} tokens but its "
                    f"num_scheduled_tokens is {seq.num_scheduled_tokens}"
                )
            start = seq.num_computed_tokens
            end = start + chunk
            input_ids += seq.tokens_at(start, end)
            positions += range(start, end)
            context_slots.append(self._tensor(seq.block_table.slots_for_range(0, end)))
            query_lens.append(chunk)
            if seq.will_sample_this_step():
                logits_rows.append(len(input_ids) - 1)
                sampling_seqs.append(seq)

        meta = AttentionMetadata.from_context_slots(context_slots, query_lens)
        # Host-side work first, so that on CUDA it overlaps the forward pass.
        logits_index = self._tensor(logits_rows)
        sampling_metadata = build_sampling_metadata(
            [seq.sampling_params for seq in sampling_seqs], self.device
        )
        with torch.no_grad():
            hidden = self.model.forward(
                self._tensor(input_ids), self._tensor(positions), self.kv_cache, meta
            )
            logits = self.model.compute_logits(hidden, logits_index)
        return ModelRunnerOutput(logits, sampling_seqs, sampling_metadata)
