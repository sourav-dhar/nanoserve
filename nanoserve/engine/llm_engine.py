"""The engine: it owns the model, the paged KV pool, the scheduler and the per-request state.

``LLMEngine(config)`` loads the model once, sizes the KV pool from what the device has left,
and wires the scheduler, the model runner and the output processor around it. Requests come in
through ``add_request`` and leave through ``abort_request`` or by finishing inside ``step``.
``add_request`` and ``abort_request`` are for use between steps only: the engine is
single-threaded.

Three decisions are made here and nowhere else:

- ``max_model_len`` defaults to the checkpoint's ``max_position_embeddings``; a larger explicit
  value raises ``ValueError``. The engine keeps a resolved copy of the config
  (``dataclasses.replace``), so the caller's config is never changed.
- The KV pool is sized after the weights are resident. An explicit ``num_kv_blocks`` is kept.
  Otherwise the free memory of a CUDA device is measured; MPS and CPU have no reliable free
  memory query, so they use the named constant ``NON_CUDA_KV_BUDGET_BYTES`` and
  ``gpu_memory_utilization`` scales that constant, not the device. A long request can therefore
  fail with a pool-size ``RequestTooLargeError`` below ``max_model_len`` on those devices.
- The ids that end generation are exactly ``model_config.eos_token_ids``. The tokenizer's single
  ``eos_token_id`` is never consulted, and a checkpoint that names no EOS id is refused.

One ``step`` is one forward pass: schedule, run the model, sample one token for every sequence
that reaches its frontier this step, advance every scheduled sequence, then turn each sampled
token into a ``RequestOutput``.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence as Seq
from dataclasses import dataclass

import torch

from nanoserve.config import EngineConfig, SamplingParams
from nanoserve.engine.model_runner import ModelRunner
from nanoserve.engine.sampler import build_sampling_metadata, make_generator, sample
from nanoserve.engine.sequence import OutputProcessor, RequestOutput
from nanoserve.kv import BlockAllocator, KVCache, compute_num_kv_blocks
from nanoserve.model import build_model
from nanoserve.scheduler import Scheduler, SchedulerPolicy, Sequence
from nanoserve.tokenizer import Tokenizer
from nanoserve.utils.logging import get_logger, log_json, log_step

NON_CUDA_KV_BUDGET_BYTES = 2 * 1024**3
"""KV budget on MPS and CPU, where free memory cannot be read reliably (read at call time)."""


@dataclass(frozen=True)
class EngineStats:
    """A snapshot of the engine's KV pool and queues, taken between steps.

    ``kv_pool_used`` is the share of the pool that is allocated, ``(total - free) / total``.
    ``kv_slot_utilization`` is the fraction of allocated KV slots that hold live tokens: the
    sum of ``num_computed_tokens`` over the sequences that hold a block table, divided by
    allocated blocks times ``block_size``; ``None`` when no block is allocated.
    ``num_steps`` counts ``step()`` calls that ran the model. The last two fields are totals
    since the engine started: sequences evicted, and the KV tokens they had computed, which
    the recompute rebuilds.
    """

    kv_blocks_total: int
    kv_blocks_free: int
    kv_pool_used: float
    kv_slot_utilization: float | None
    num_running: int
    num_waiting: int
    num_steps: int
    num_preemptions_total: int
    num_discarded_tokens_total: int

    def to_dict(self) -> dict[str, int | float | None]:
        """The fields as a plain dict (``kv_slot_utilization`` is ``None`` with no allocation)."""
        return dataclasses.asdict(self)


class EngineError(RuntimeError):
    """The engine hit a state it cannot continue from, or a request ended with an error.

    ``texts`` is set only by ``LLM.generate`` and ``LLM.chat`` when some requests ended with
    ``finish_reason == "error"``: one entry per prompt, in prompt order, the text of every
    request that ran to its end and ``None`` for each one that failed. It is ``None`` when the
    error has no per-prompt result (an empty schedule in ``step``).
    """

    def __init__(self, message: str, texts: list[str | None] | None = None) -> None:
        super().__init__(message)
        self.texts = texts


def _free_kv_bytes(device: str) -> int:
    """The memory the KV pool may be sized from: free CUDA memory, else the fixed budget."""
    if device == "cuda":
        return int(torch.cuda.mem_get_info()[0])
    return NON_CUDA_KV_BUDGET_BYTES


class EngineGenerators:
    """The random generators of the engine: one shared, one per seeded request.

    A request whose ``params.seed`` is not ``None`` (seed 0 included: the test is ``is not
    None``, never truthiness) gets its own generator, created once and cached by request id;
    every other request shares the generator seeded with ``engine_seed``. ``release`` drops a
    request's generator when it finishes or is aborted, so a reused request id starts a fresh
    stream instead of continuing the old one.
    """

    def __init__(self, engine_seed: int, device: str) -> None:
        self.device = device
        self.shared = make_generator(engine_seed, device)
        self._per_request: dict[str, torch.Generator] = {}

    @property
    def num_cached(self) -> int:
        """How many per-request generators are held."""
        return len(self._per_request)

    def for_rows(self, rows: Seq[tuple[str, SamplingParams]]) -> list[torch.Generator]:
        """One generator per ``(request_id, params)`` row, in row order."""
        out: list[torch.Generator] = []
        for request_id, params in rows:
            if params.seed is None:
                out.append(self.shared)
                continue
            if request_id not in self._per_request:
                self._per_request[request_id] = make_generator(params.seed, self.device)
            out.append(self._per_request[request_id])
        return out

    def release(self, request_id: str) -> None:
        """Drop a request's generator; an id with none is fine."""
        self._per_request.pop(request_id, None)


class LLMEngine:
    """Model, KV pool, scheduler and request state for one process.

    Attributes:
        config: The resolved copy of the caller's config (``max_model_len`` and
            ``num_kv_blocks`` filled in).
        model, model_config, model_path, tokenizer: The loaded checkpoint.
        eos_token_ids: Exactly ``model_config.eos_token_ids``.
        max_model_len: Longest sequence (prompt plus output) a request may reach.
        allocator, kv_cache, scheduler, runner, output_processor, generators: The parts.

    Invariant: an entry of ``_seqs`` always means a live scheduler sequence. ``step`` drops a
    finished sequence in the same step it finishes (scheduler blocks, generator, processor state
    and the ``_seqs`` entry together), and ``abort_request`` does the same for an abort. A stale
    entry would strand generator and processor state, and would let a reused request id
    overwrite it.
    """

    def __init__(self, config: EngineConfig) -> None:
        """Load the model, size the pool, wire the parts and log ``engine_ready``.

        The model is loaded before ``max_model_len`` is checked (the limit comes from the
        checkpoint's own config), so an invalid ``max_model_len`` raises ``ValueError`` only after
        the weights are resident. ``engine_ready`` always carries ``kv_budget_bytes``; it is
        ``None`` when ``num_kv_blocks`` was given explicitly.
        """
        self.logger = get_logger()
        # The model is built first: free memory is measured after the weights are resident.
        self.model, self.model_config, self.model_path = build_model(
            config.model,
            model_dir=config.model_dir,
            device=config.device,
            dtype=config.dtype,
            attention_backend=config.attention_backend,
        )
        self.tokenizer = Tokenizer(self.model_path)

        self.eos_token_ids: tuple[int, ...] = tuple(self.model_config.eos_token_ids)
        if not self.eos_token_ids:
            raise ValueError(
                f"the checkpoint at {self.model_path} names no eos_token_id in its "
                "generation_config.json or config.json, so the engine has nothing to stop on"
            )

        limit = self.model_config.max_position_embeddings
        max_model_len = limit if config.max_model_len is None else config.max_model_len
        if max_model_len > limit:
            raise ValueError(
                f"max_model_len ({max_model_len}) exceeds the checkpoint's "
                f"max_position_embeddings ({limit})"
            )
        self.max_model_len = max_model_len

        kv_budget_bytes: int | None = None
        num_blocks = config.num_kv_blocks
        if num_blocks is None:
            kv_budget_bytes = _free_kv_bytes(config.device)
            bytes_per_token = (
                2
                * self.model.num_layers
                * self.model.num_kv_heads
                * self.model.head_dim
                * config.dtype.itemsize
            )
            num_blocks = compute_num_kv_blocks(
                kv_budget_bytes, config.gpu_memory_utilization, bytes_per_token, config.block_size
            )
        self.config = dataclasses.replace(
            config, max_model_len=max_model_len, num_kv_blocks=num_blocks
        )

        self.allocator = BlockAllocator(num_blocks)
        self.kv_cache = KVCache(
            num_layers=self.model.num_layers,
            num_blocks=num_blocks,
            block_size=config.block_size,
            num_kv_heads=self.model.num_kv_heads,
            head_dim=self.model.head_dim,
            dtype=config.dtype,
            device=config.device,
        )
        self.scheduler = Scheduler(
            SchedulerPolicy.from_engine_config(self.config), self.allocator, config.block_size
        )
        self.runner = ModelRunner(self.model, self.kv_cache)
        self.output_processor = OutputProcessor(self.tokenizer, self.eos_token_ids)
        self.generators = EngineGenerators(config.seed, config.device)
        self._seqs: dict[str, Sequence] = {}
        self.kv_budget_bytes: int | None = kv_budget_bytes  # None: num_kv_blocks was explicit
        self._num_steps = 0
        self._num_preemptions_total = 0
        self._num_discarded_tokens_total = 0

        log_json(
            self.logger,
            "engine_ready",
            model=config.model,
            num_kv_blocks=num_blocks,
            block_size=config.block_size,
            max_model_len=max_model_len,
            device=config.device,
            dtype=str(config.dtype),
            kv_budget_bytes=kv_budget_bytes,  # None when num_kv_blocks was given explicitly
        )

    # --- request lifecycle ---
    def add_request(
        self,
        prompt: str | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        prompt_token_ids: list[int] | None = None,
    ) -> Sequence:
        """Queue a request given as text or as token ids (exactly one of the two).

        ``prompt`` is encoded with the tokenizer's special tokens (a Gemma prompt gets its one
        BOS), so text that was already rendered through a chat template would get a second BOS;
        pass the ids of ``Tokenizer.apply_chat_template`` as ``prompt_token_ids`` instead.
        ``sampling_params=None`` means ``SamplingParams()``.

        The call is atomic: it raises ``ValueError`` (both or neither prompt, an empty prompt,
        an id outside the vocabulary in the prompt or in ``stop_token_ids``, a request id that
        is still queued or running) or ``RequestTooLargeError`` without changing the scheduler,
        the allocator, the output processor, the generators or the request table. Call it
        between steps only.
        """
        if (prompt is None) == (prompt_token_ids is None):
            raise ValueError("pass exactly one of prompt and prompt_token_ids")
        params = SamplingParams() if sampling_params is None else sampling_params
        ids = self.tokenizer.encode(prompt) if prompt_token_ids is None else prompt_token_ids
        seq = Sequence(ids, params, request_id)

        vocab_size = self.model_config.vocab_size
        for name, token_ids in (
            ("prompt_token_ids", seq.prompt_token_ids),
            ("stop_token_ids", seq.sampling_params.stop_token_ids),
        ):
            bad = [t for t in token_ids if t >= vocab_size]
            if bad:
                raise ValueError(
                    f"{name} must be below the vocabulary size {vocab_size}, got {bad[0]}"
                )

        self.scheduler.add_sequence(seq)  # raises before anything else is touched
        self.output_processor.register(seq)
        self._seqs[seq.request_id] = seq
        return seq

    def abort_request(self, request_id: str) -> bool:
        """Cancel a queued or running request and drop everything the engine holds for it.

        Returns whether a live request was found; an unknown id returns False and changes
        nothing. Call it between steps only (the engine is single-threaded).
        """
        seq = self._seqs.get(request_id)
        if seq is None:
            return False
        aborted = self.scheduler.abort(request_id)
        if aborted:
            self.generators.release(request_id)
            self.output_processor.cleanup(seq)
            del self._seqs[request_id]
        return aborted

    def has_unfinished(self) -> bool:
        """Whether any request is still queued or running."""
        return self.scheduler.has_unfinished()

    def stats(self) -> EngineStats:
        """Snapshot the pool, the queues and the cumulative counters (engine thread only).

        Call it between steps. Allocated blocks are ``total - free``; no block is shared
        between tables in this engine, so that equals the sum of the live tables' lengths.
        Only running sequences hold a table (admission creates it, ``_preempt`` and
        ``free_finished`` drop it), so the sum goes over ``scheduler.running``.
        """
        total = self.allocator.num_blocks
        free = self.allocator.num_free_blocks
        allocated = total - free
        utilization: float | None = None
        if allocated > 0:
            # Prefix sharing (a later session) would make ``total - free`` differ from the sum of
            # the table lengths, so this formula must become refcount-aware then.
            computed = sum(seq.num_computed_tokens for seq in self.scheduler.running)
            utilization = computed / (allocated * self.config.block_size)
        return EngineStats(
            kv_blocks_total=total,
            kv_blocks_free=free,
            kv_pool_used=allocated / total,
            kv_slot_utilization=utilization,
            num_running=self.scheduler.num_running,
            num_waiting=self.scheduler.num_waiting,
            num_steps=self._num_steps,
            num_preemptions_total=self._num_preemptions_total,
            num_discarded_tokens_total=self._num_discarded_tokens_total,
        )

    def _fail_nonfinite_rows(
        self, rows: list[Sequence], logits: torch.Tensor
    ) -> tuple[list[Sequence], list[int], dict[str, RequestOutput]] | None:
        """Fail the rows whose logits have no finite maximum and sample the others again.

        ``sample`` raises ``ValueError`` before touching any generator when a row's maximum is
        not finite (a row with some ``-inf`` entries and a finite maximum is legal, so the test
        is the sampler's own: ``isfinite(logits.max(-1))``). If no row is bad the error comes
        from elsewhere, an engine bug: the method returns None and the caller re-raises. Each
        bad row's request is aborted (``finish_reason`` ``"error"``), its generator and processor
        state are dropped, and it leaves ``_seqs``. The healthy rows are sampled again with
        their own generators.
        Returns the healthy rows, their token ids and the error outputs by request id.
        """
        bad = ~torch.isfinite(logits.max(dim=-1).values)
        if not bool(bad.any()):
            return None
        bad_rows = set(bad.nonzero().flatten().tolist())
        failed: dict[str, RequestOutput] = {}
        for index in sorted(bad_rows):
            seq = rows[index]
            self.scheduler.abort(seq.request_id)
            seq.finish_reason = "error"
            self.generators.release(seq.request_id)
            failed[seq.request_id] = self.output_processor.fail(seq)
            del self._seqs[seq.request_id]
        keep = [i for i in range(len(rows)) if i not in bad_rows]
        healthy = [rows[i] for i in keep]
        if not healthy:
            return [], [], failed
        generators = self.generators.for_rows(
            [(seq.request_id, seq.sampling_params) for seq in healthy]
        )
        index = torch.tensor(keep, dtype=torch.int64, device=logits.device)
        token_ids = sample(
            logits[index],
            build_sampling_metadata([seq.sampling_params for seq in healthy], logits.device.type),
            generators,
        ).tolist()
        return healthy, token_ids, failed

    @torch.inference_mode()
    def step(self) -> list[RequestOutput]:
        """Run one scheduling step and return one output per sequence that sampled in it.

        An idle engine returns ``[]``. A step in which every scheduled sequence is still inside
        its prompt runs the model (the KV cache must be filled) but samples nothing and returns
        ``[]``. A finished request is dropped, everything it held released, in the step that
        finishes it. An empty schedule while requests are unfinished is a scheduler bug and
        raises ``EngineError`` instead of looping forever.

        A row of logits with no finite maximum fails only its own request: it is aborted with
        ``finish_reason == "error"`` and gets an output with ``token_id=None``, and the other
        rows are sampled as usual. Any other exception propagates and the engine is then not
        reusable.
        """
        scheduler_output = self.scheduler.schedule()
        self._num_preemptions_total += scheduler_output.num_preempted
        self._num_discarded_tokens_total += scheduler_output.num_discarded_tokens
        if scheduler_output.is_empty:
            if self.scheduler.has_unfinished():
                raise EngineError(
                    f"the scheduler scheduled nothing with {self.scheduler.num_waiting} waiting "
                    f"and {self.scheduler.num_running} running requests"
                )
            return []
        scheduled = scheduler_output.scheduled
        self._num_steps += 1

        # The runner reads will_sample_this_step() itself, before anything advances.
        result = self.runner.execute(scheduled)
        rows = result.sampling_seqs
        failed: dict[str, RequestOutput] = {}
        healthy = rows
        token_ids: list[int] = []
        if rows:
            generators = self.generators.for_rows(
                [(seq.request_id, seq.sampling_params) for seq in rows]
            )
            try:
                token_ids = sample(result.logits, result.sampling_metadata, generators).tolist()
            except ValueError:
                # Still before anything advances, so no token is ever appended for a failed row.
                handled = self._fail_nonfinite_rows(rows, result.logits)
                if handled is None:
                    raise
                healthy, token_ids, failed = handled

        for item in scheduled:
            if not item.seq.status.is_finished:  # a failed row was aborted above
                item.seq.advance_computed()

        outputs: list[RequestOutput] = []
        sampled = dict(zip((seq.request_id for seq in healthy), token_ids, strict=True))
        for seq in rows:  # one output per sampling row, in row order
            if seq.request_id in failed:
                outputs.append(failed[seq.request_id])
                continue
            output = self.output_processor.process(seq, sampled[seq.request_id])
            if output.finished:
                self.scheduler.free_finished(seq)
                self.generators.release(seq.request_id)
                self.output_processor.cleanup(seq)
                del self._seqs[seq.request_id]
            outputs.append(output)

        if self.logger.isEnabledFor(logging.DEBUG):
            log_step(
                self.logger,
                num_scheduled=len(scheduled),
                num_batched_tokens=int(scheduler_output.num_batched_tokens),
                num_sampled=len(rows),
                num_finished=sum(1 for output in outputs if output.finished),
                num_preempted=int(scheduler_output.num_preempted),
                num_discarded_tokens=int(scheduler_output.num_discarded_tokens),
                num_waiting=self.scheduler.num_waiting,
                num_running=self.scheduler.num_running,
                num_free_blocks=self.allocator.num_free_blocks,
            )
        return outputs


class LLM:
    """The offline front end: give it prompts, get texts back.

    ``LLM(model, **engine_kwargs)`` builds ``EngineConfig.from_env(model=model, **engine_kwargs)``
    and an :class:`LLMEngine`; ``generate`` and ``chat`` run a whole batch to completion and
    return one text per prompt, in prompt order. The engine is ``LLM.engine``.

    Defaults to know before you call it (nothing here is changed from the engine's own):

    - ``SamplingParams()`` samples at temperature 1.0 and stops after ``max_tokens=128`` tokens.
    - The engine seed defaults to 0, so ``LLM().generate(prompt)`` samples but is repeatable
      within one process (requests that share the engine generator draw from one stream, so a
      request's text also depends on what ran before it). Pass ``temperature=0.0`` for greedy.
    - The device and dtype are picked automatically. The device is the first available of
      CUDA, then MPS, then CPU; the dtype is BF16 only where it is supported (on MPS, only if
      the BF16 probe passes) and otherwise FP32. ``NANOSERVE_DEVICE`` overrides the device, and
      ``device`` and ``dtype`` arguments win over both.
    - :meth:`chat` applies the model's chat template without ``enable_thinking``, so on Qwen3
      the answer may start with visible ``<think>`` text and run out of ``max_tokens`` before
      any answer appears. Pass ``chat_template_kwargs={"enable_thinking": False}`` to turn that off.
    - ``generate`` encodes each prompt as text with the tokenizer's special tokens. A chat that
      was rendered to text with ``tokenize=False`` and passed to ``generate`` would get a second
      BOS on a Gemma model. Use :meth:`chat`, which feeds the template's own ids to the engine.

    The returned text is what a streaming client would have received: the concatenation of the
    ``delta_text`` of every step, so it never contains a stop string or the stop token.

    ``generate`` and ``chat`` step the engine until it is idle, so they run every request in the
    engine to completion, including requests added directly through ``llm.engine``, and drop
    those requests' outputs (only this call's requests are returned).
    """

    def __init__(self, model: str = "Qwen/Qwen3-0.6B", **engine_kwargs: object) -> None:
        self.engine = LLMEngine(EngineConfig.from_env(model=model, **engine_kwargs))

    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        """Complete every prompt and return the texts in prompt order (not finish order).

        ``sampling_params`` is ``None`` (``SamplingParams()`` for all), one object for all, or a
        list with one entry per prompt; a list of the wrong length raises ``ValueError`` before
        anything is queued.

        The call is atomic on the way in: if queuing a prompt raises (``ValueError``,
        ``RequestTooLargeError``), the prompts already queued are aborted and the error is
        re-raised, so the engine is as it was. If a request ends with ``finish_reason ==
        "error"`` (a non-finite logits row), the other requests are still run to completion,
        and then ``EngineError`` names the failed request ids and carries the other prompts'
        texts in ``EngineError.texts`` (prompt order, ``None`` for a failed prompt); the engine
        is reusable. Any other exception during the run aborts this call's unfinished requests
        and propagates, but the engine is then not guaranteed to be reusable.
        """
        if isinstance(prompts, str):
            raise TypeError("prompts must be a list of strings, not a single string")
        params = self._params_per_prompt(len(prompts), sampling_params)
        queued = [
            {"prompt": prompt, "sampling_params": one} for prompt, one in zip(prompts, params)
        ]
        return self._run(queued)

    def chat(
        self,
        messages_list: list[list[dict[str, str]]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        chat_template_kwargs: dict[str, object] | None = None,
    ) -> list[str]:
        """Like :meth:`generate`, with one chat (a list of role/content messages) per prompt.

        Each chat is rendered by the tokenizer's chat template straight to token ids, which are
        passed to the engine as they are (no second BOS). ``chat_template_kwargs`` (for example
        ``{"enable_thinking": False}``) goes to the template for every chat of the batch. A
        tokenizer without a chat template, or a ``chat_template_kwargs`` that is not a dict or
        has a non-string key or names a reserved key
        (``nanoserve.tokenizer.RESERVED_TEMPLATE_KWARGS``), raises ``ValueError`` before anything
        is queued.
        """
        params = self._params_per_prompt(len(messages_list), sampling_params)
        tokenizer = self.engine.tokenizer
        tokenizer.check_template_kwargs(chat_template_kwargs)  # before encoding any chat
        ids = [
            tokenizer.apply_chat_template(messages, chat_template_kwargs=chat_template_kwargs)
            for messages in messages_list
        ]
        queued = [
            {"prompt_token_ids": prompt_ids, "sampling_params": one}
            for prompt_ids, one in zip(ids, params)
        ]
        return self._run(queued)

    @staticmethod
    def _params_per_prompt(
        count: int, sampling_params: SamplingParams | list[SamplingParams] | None
    ) -> list[SamplingParams]:
        """One ``SamplingParams`` per prompt; a list of the wrong length raises ``ValueError``."""
        if sampling_params is None:
            return [SamplingParams() for _ in range(count)]
        if isinstance(sampling_params, SamplingParams):
            return [sampling_params] * count
        if len(sampling_params) != count:
            raise ValueError(
                f"got {len(sampling_params)} sampling_params for {count} prompts; "
                "pass one SamplingParams or one per prompt"
            )
        return list(sampling_params)

    def _abort_all(self, request_ids: list[str]) -> None:
        """Abort each request; a failing abort is logged and never replaces the caller's error.

        Called from an ``except`` block that re-raises the original exception, so nothing here
        may raise: every abort is tried, and each failure is logged with its request id.
        """
        for request_id in request_ids:
            try:
                self.engine.abort_request(request_id)
            except Exception:
                self.engine.logger.exception("abort of request %s failed", request_id)

    def _run(self, requests: list[dict[str, object]]) -> list[str]:
        """Queue every request, run the engine dry, and return the texts in request order."""
        engine = self.engine
        request_ids: list[str] = []
        try:
            for request in requests:
                request_ids.append(engine.add_request(**request).request_id)
        except BaseException:
            self._abort_all(request_ids)
            raise

        pieces: dict[str, list[str]] = {request_id: [] for request_id in request_ids}
        failed: list[str] = []
        try:
            # ``step`` raises EngineError on an empty schedule with unfinished work, so this
            # loop cannot spin forever; it needs no cap of its own.
            while engine.has_unfinished():
                for output in engine.step():
                    if output.request_id not in pieces:
                        continue
                    pieces[output.request_id].append(output.delta_text)
                    if output.finish_reason == "error":
                        failed.append(output.request_id)
        except BaseException:
            self._abort_all(request_ids)
            raise
        if failed:
            raise EngineError(
                f"request(s) {', '.join(failed)} ended with finish_reason 'error' "
                "(non-finite logits); the other requests were run to completion",
                texts=[
                    None if request_id in failed else "".join(pieces[request_id])
                    for request_id in request_ids
                ],
            )
        return ["".join(pieces[request_id]) for request_id in request_ids]
