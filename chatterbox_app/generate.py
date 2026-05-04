import re
from pathlib import Path
from datetime import datetime

import torch
import soundfile as sf

from chatterbox_app.compat import DEVICE, logger
from chatterbox_app.model import get_tts_model
from chatterbox_app.text import split_text_into_chunks, set_seed, SplitType


def _slug_from_text(text: str) -> str:
    words = re.sub(r"[^\w\s]", "", text).split()[:3]
    slug = "_".join(words).lower()
    return slug[:16].rstrip("_")


def generate_speech(
    text: str,
    audio_prompt_path: str | None = None,
    exaggeration: float = 0.5,
    temperature: float = 0.5,
    cfg_weight: float = 0.5,
    chunk_size: int = 400,
    seed: int = 0,
    output_path: str | None = None,
    debug: bool = False,
    turbo: bool = False,
    sentence_gap: float = 0.3,
) -> Path:
    model = get_tts_model(turbo=turbo)

    if seed != 0:
        set_seed(seed)

    chunk_pairs = split_text_into_chunks(text, chunk_size)
    chunks = [t for t, _ in chunk_pairs]
    split_types = [s for _, s in chunk_pairs]
    logger.info(f"Processing {len(chunks)} chunk(s)")

    if debug:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_dir = Path("outputs") / f"debug_{timestamp}"
        debug_dir.mkdir(parents=True, exist_ok=True)
        manifest_lines = [f"Chunk size: {chunk_size}", f"Sentence gap: {sentence_gap}s", f"Total chunks: {len(chunks)}", ""]
        for ci, (ct, st) in enumerate(chunk_pairs):
            manifest_lines.append(f"--- Chunk {ci + 1} ({len(ct)} chars) [{st.value}] ---")
            manifest_lines.append(ct)
            manifest_lines.append("")
        (debug_dir / "chunks.txt").write_text("\n".join(manifest_lines))
        logger.info(f"Debug: saved chunk manifest to {debug_dir / 'chunks.txt'}")

    wavs = []
    for i, chunk in enumerate(chunks):
        logger.info(f"Generating chunk {i + 1}/{len(chunks)}: '{chunk[:50]}...'")
        wav = model.generate(
            chunk,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            temperature=temperature,
            cfg_weight=cfg_weight,
        )
        if DEVICE == "mps":
            torch.mps.synchronize()
        elif DEVICE == "cuda":
            torch.cuda.synchronize()
        wavs.append(wav.cpu())

        if debug:
            chunk_wav = wav.cpu().float().squeeze(0).numpy()
            sf.write(str(debug_dir / f"chunk_{i + 1:03d}.wav"), chunk_wav, model.sr)
            logger.info(f"Debug: saved chunk {i + 1} audio to {debug_dir / f'chunk_{i + 1:03d}.wav'}")

        if DEVICE == "mps":
            torch.mps.empty_cache()
        elif DEVICE == "cuda":
            torch.cuda.empty_cache()

    if len(wavs) > 1:
        parts = [wavs[0]]
        for i, wav in enumerate(wavs[1:], start=1):
            if split_types[i] == SplitType.SENTENCE and sentence_gap > 0:
                silence_samples = int(sentence_gap * model.sr)
                silence = torch.zeros(1, silence_samples, dtype=wavs[0].dtype)
                parts.append(silence)
            parts.append(wav)
        final_wav = torch.cat(parts, dim=1)
    else:
        final_wav = wavs[0]

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slug_from_text(text)
        output_path = output_dir / f"tts_{timestamp}_{slug}.wav"
    else:
        output_path = Path(output_path)

    sf.write(str(output_path), final_wav.cpu().float().squeeze(0).numpy(), model.sr)
    logger.info(f"Saved to {output_path}")
    return output_path
