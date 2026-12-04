import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_parametrize_id_does_not_trigger_device_skip(device):
    # The ids "cuda" and "mps" appear in item.keywords, but only real markers
    # may cause a skip. This must run (not skip) on machines without that device.
    assert device in {"cpu", "cuda", "mps"}
