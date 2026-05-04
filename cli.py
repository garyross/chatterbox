import chatterbox_app.compat  # noqa: F401 — must be first to apply torch.load patch

import argparse
import sys

from chatterbox_app.generate import generate_speech


def main():
    parser = argparse.ArgumentParser(
        description="Chatterbox-TTS: Text-to-speech with voice cloning on Apple Silicon"
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize (or use --file)")
    parser.add_argument("--file", "-f", help="Read text from a file instead of the command line")
    parser.add_argument("--voice", help="Path to reference WAV for voice cloning (6+ seconds recommended)")
    parser.add_argument("-o", "--output", help="Output WAV path (default: outputs/tts_<timestamp>.wav)")
    parser.add_argument("--exaggeration", type=float, default=0.5, help="Speech expressiveness (default: 0.5)")
    parser.add_argument("--temperature", type=float, default=0.5, help="Sampling temperature (default: 0.5)")
    parser.add_argument("--cfg-weight", type=float, default=0.5, help="CFG/pace weight (default: 0.5)")
    parser.add_argument("--chunk-size", type=int, default=400, help="Max chars per chunk (default: 400)")
    parser.add_argument("--sentence-gap", type=float, default=0.3, help="Silence in seconds between sentence chunks (default: 0.3, mid-sentence splits get no gap)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed, 0 for random (default: 0)")
    parser.add_argument("--debug", action="store_true", help="Save individual chunk WAVs and text manifest to outputs/debug_*/")
    parser.add_argument("--text-only", action="store_true", help="Show how text would be chunked without generating audio")
    parser.add_argument("--turbo", action="store_true", default=True, help="Use ChatterboxTurboTTS model (default)")
    parser.add_argument("--standard", action="store_true", help="Use standard ChatterboxTTS model instead of Turbo")


    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            text = f.read().strip()
    elif args.text:
        text = args.text
    else:
        parser.error("provide text as an argument or use --file/-f")

    if args.text_only:
        from chatterbox_app.text import split_text_into_chunks
        chunk_pairs = split_text_into_chunks(text, args.chunk_size)
        print(f"Chunk size: {args.chunk_size}")
        print(f"Total chunks: {len(chunk_pairs)}")
        print()
        for i, (chunk, split_type) in enumerate(chunk_pairs):
            print(f"--- Chunk {i + 1} ({len(chunk)} chars) [{split_type.value}] ---")
            print(chunk)
            print()
        return

    try:
        output = generate_speech(
            text=text,
            audio_prompt_path=args.voice,
            exaggeration=args.exaggeration,
            temperature=args.temperature,
            cfg_weight=args.cfg_weight,
            chunk_size=args.chunk_size,
            seed=args.seed,
            output_path=args.output,
            debug=args.debug,
            turbo=not args.standard,
            sentence_gap=args.sentence_gap,
        )
        print(f"Saved to {output}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
