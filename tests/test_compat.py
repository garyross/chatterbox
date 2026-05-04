import torch

from chatterbox_app.compat import DEVICE, _PATCH_APPLIED


def test_patch_is_applied():
    assert _PATCH_APPLIED is True


def test_device_is_string():
    assert isinstance(DEVICE, str)
    assert DEVICE in ("cpu", "mps", "cuda")


def test_torch_load_is_patched():
    # The patched function should accept map_location=None without error
    # and the function name should differ from the original C-level load
    assert callable(torch.load)
    assert torch.load.__name__ == "patched_load"
