"""SchedulerPolicy: field order, defaults, validation, and the EngineConfig bridge.

The policy is a few numbers, so these tests pin the constructor (positional order
included), reject every bad value by name, and check that ``from_engine_config`` copies
what it should and nothing else.
"""

import dataclasses

import numpy as np
import pytest

from nanoserve.config import EngineConfig
from nanoserve.scheduler import SchedulerPolicy

SIZE_FIELDS = ("max_num_seqs", "max_num_batched_tokens", "block_size", "max_model_len")


def make_policy(**overrides):
    values = {
        "max_num_seqs": 7,
        "max_num_batched_tokens": 60,
        "block_size": 5,
        "max_model_len": 48,
    }
    return SchedulerPolicy(**{**values, **overrides})


def test_defaults_and_fields():
    # Positional order: the four sizes, then the three switches.
    policy = SchedulerPolicy(7, 60, 5, 48)
    assert policy.max_num_seqs == 7
    assert policy.max_num_batched_tokens == 60
    assert policy.block_size == 5
    assert policy.max_model_len == 48
    assert policy.enable_preemption is True
    assert policy.preemption_mode == "recompute"
    assert policy.enable_chunked_prefill is True
    assert [f.name for f in dataclasses.fields(SchedulerPolicy)] == [
        *SIZE_FIELDS,
        "enable_preemption",
        "preemption_mode",
        "enable_chunked_prefill",
    ]
    # max_model_len is required: a model length is a fact about the loaded model.
    with pytest.raises(TypeError):
        SchedulerPolicy(7, 60, 5)  # type: ignore[call-arg]


@pytest.mark.parametrize("name", SIZE_FIELDS)
@pytest.mark.parametrize("bad", [0, -3, True, 2.0, "4"])
def test_integer_fields_validated(name, bad):
    with pytest.raises(ValueError, match=name):
        make_policy(**{name: bad})


@pytest.mark.parametrize("name", SIZE_FIELDS)
def test_numpy_ints_are_stored_as_int(name):
    policy = make_policy(**{name: np.int64(9)})
    value = getattr(policy, name)
    assert value == 9
    assert type(value) is int


def test_swap_is_not_a_mode():
    with pytest.raises(ValueError, match="swap preemption is not implemented"):
        make_policy(preemption_mode="swap")
    with pytest.raises(ValueError, match="preemption_mode"):
        make_policy(preemption_mode="other")
    with pytest.raises(ValueError, match="preemption_mode"):
        make_policy(preemption_mode=3)


@pytest.mark.parametrize("name", ["enable_preemption", "enable_chunked_prefill"])
@pytest.mark.parametrize("bad", [1, 0, "yes", None])
def test_bool_fields_validated(name, bad):
    with pytest.raises(ValueError, match=name):
        make_policy(**{name: bad})
    assert getattr(make_policy(**{name: False}), name) is False


def test_from_engine_config_copies_fields():
    cfg = EngineConfig(
        device="cpu",
        block_size=5,
        max_num_seqs=7,
        max_num_batched_tokens=60,
        max_model_len=48,
        enable_preemption=False,
    )
    policy = SchedulerPolicy.from_engine_config(cfg)
    assert policy == SchedulerPolicy(
        max_num_seqs=7,
        max_num_batched_tokens=60,
        block_size=5,
        max_model_len=48,
        enable_preemption=False,
        preemption_mode="recompute",
        enable_chunked_prefill=True,
    )


def test_from_engine_config_requires_max_model_len():
    cfg = EngineConfig(device="cpu", block_size=5, max_num_seqs=7, max_num_batched_tokens=60)
    assert cfg.max_model_len is None
    with pytest.raises(ValueError, match="max_model_len"):
        SchedulerPolicy.from_engine_config(cfg)


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(SchedulerPolicy)])
def test_policy_is_immutable(field):
    # A limit changed after construction would skip validation (a budget below a request
    # the scheduler already admitted can leave the engine with nothing to run), so the
    # policy is frozen and a change means building a new one.
    policy = make_policy()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(policy, field, getattr(policy, field))
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_num_batched_tokens = 3
