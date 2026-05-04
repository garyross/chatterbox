from chatterbox_app.compat import logger

import chatterbox_app.compat as compat

_tts_model = None
_turbo_model = None


def get_tts_model(turbo: bool = False):
    if turbo:
        return _get_turbo_model()
    return _get_standard_model()


def _get_standard_model():
    global _tts_model
    if _tts_model is not None:
        return _tts_model

    try:
        from chatterbox.src.chatterbox.tts import ChatterboxTTS
    except ImportError:
        from chatterbox import ChatterboxTTS

    DEVICE = compat.DEVICE

    if DEVICE == "mps":
        logger.info("Loading ChatterboxTTS model to CPU...")
        _tts_model = ChatterboxTTS.from_pretrained("cpu")
        logger.info(f"Moving model components to {DEVICE}...")
        try:
            for name in ("t3", "s3gen", "ve"):
                component = getattr(_tts_model, name, None)
                if component is not None:
                    setattr(_tts_model, name, component.to(DEVICE))
                    logger.info(f"  {name} -> {DEVICE}")
            _tts_model.device = DEVICE
            logger.info(f"All model components moved to {DEVICE}")
        except Exception as e:
            logger.warning(f"Failed to move some components to {DEVICE}: {e}")
            logger.info("Falling back to CPU mode for stability")
            compat.DEVICE = "cpu"
            _tts_model.device = "cpu"
    else:
        logger.info(f"Loading ChatterboxTTS model to {DEVICE}...")
        _tts_model = ChatterboxTTS.from_pretrained(DEVICE)

    logger.info(f"Model ready on {_tts_model.device}")
    return _tts_model


def _get_turbo_model():
    global _turbo_model
    if _turbo_model is not None:
        return _turbo_model

    from chatterbox.tts_turbo import ChatterboxTurboTTS

    DEVICE = compat.DEVICE

    if DEVICE == "mps":
        logger.info("Loading ChatterboxTurboTTS on CPU (MPS not supported for turbo)")
        _turbo_model = ChatterboxTurboTTS.from_pretrained(device="cpu")
    else:
        logger.info(f"Loading ChatterboxTurboTTS model to {DEVICE}...")
        _turbo_model = ChatterboxTurboTTS.from_pretrained(device=DEVICE)

    logger.info(f"Turbo model ready on {_turbo_model.device}")
    return _turbo_model
