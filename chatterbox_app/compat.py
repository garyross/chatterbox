import os
import sys
import warnings
import logging

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatterbox_app")

import torch

_PATCH_APPLIED = False


def _apply_torch_load_patch():
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    original_load = torch.load

    def patched_load(f, map_location=None, **kwargs):
        if map_location is None:
            map_location = "cpu"
        return original_load(f, map_location=map_location, **kwargs)

    torch.load = patched_load
    if "torch" in sys.modules:
        sys.modules["torch"].load = patched_load

    _PATCH_APPLIED = True
    logger.info("Applied torch.load device mapping patch")


_apply_torch_load_patch()


def _detect_device() -> str:
    override = os.environ.get("CHATTERBOX_DEVICE")
    if override:
        logger.info(f"Using device override from CHATTERBOX_DEVICE: {override}")
        return override
    if torch.backends.mps.is_available():
        logger.info("Using MPS (Apple Silicon GPU)")
        return "mps"
    if torch.cuda.is_available():
        logger.info("Using CUDA GPU")
        return "cuda"
    logger.info("Using CPU")
    return "cpu"


DEVICE = _detect_device()
