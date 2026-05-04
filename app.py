import chatterbox_app.compat  # noqa: F401 — must be first to apply torch.load patch

import argparse
import socket
import numpy as np
import torch
import gradio as gr

from chatterbox_app.compat import DEVICE, logger
from chatterbox_app.model import get_tts_model
from chatterbox_app.generate import generate_speech


def generate_tts_audio(
    text_input: str,
    audio_prompt_path_input: str,
    exaggeration_input: float,
    cfg_weight_input: float,
    chunk_size: int,
    seed_num_input: int,
    temperature_input: float,
    sentence_gap_input: float,
    debug_input: bool,
    model_type_input: str,
) -> tuple[int, np.ndarray]:
    output_path = generate_speech(
        text=text_input,
        audio_prompt_path=audio_prompt_path_input,
        exaggeration=exaggeration_input,
        temperature=temperature_input,
        cfg_weight=cfg_weight_input,
        chunk_size=chunk_size,
        seed=int(seed_num_input),
        output_path=None,
        debug=debug_input,
        turbo=(model_type_input == "Turbo"),
        sentence_gap=sentence_gap_input,
    )

    import soundfile as sf
    wav, sr = sf.read(str(output_path))
    return sr, wav


with gr.Blocks(
    title="Chatterbox-TTS",
) as demo:

    gr.Markdown(
        "# Chatterbox\n"
        "Generate speech from text with optional voice cloning."
    )

    text = gr.Textbox(
        value="Hello! This is a test of the Chatterbox text-to-speech system",
        label="Text to synthesize",
        max_lines=10,
        lines=5,
    )

    ref_wav = gr.Audio(
        type="filepath",
        label="Reference audio for voice cloning (optional, 6+ seconds recommended)",
        sources=["upload", "microphone"],
    )

    with gr.Row():
        exaggeration = gr.Slider(
            0.25, 2, step=0.05,
            label="Exaggeration (neutral ~0.5, extreme values can be unstable)",
            value=0.5,
        )
        cfg_weight = gr.Slider(
            0.2, 1, step=0.05,
            label="CFG / Pace",
            value=0.5,
        )

    with gr.Accordion("Advanced", open=False):
        chunk_size = gr.Slider(
            100, 400, step=25,
            label="Chunk size (characters)",
            value=250,
        )
        seed_num = gr.Number(
            value=0,
            label="Seed (0 = random)",
            precision=0,
        )
        temp = gr.Slider(
            0.05, 5, step=0.05,
            label="Temperature",
            value=0.5,
        )
        sentence_gap = gr.Slider(
            0.0, 1.0, step=0.05,
            label="Sentence gap (seconds of silence between sentences, 0 = no gap)",
            value=0.3,
        )
        model_type = gr.Radio(
            choices=["Turbo", "Standard"],
            value="Turbo",
            label="Model",
        )
        debug_mode = gr.Checkbox(
            value=False,
            label="Debug mode (save individual chunk WAVs to outputs/debug_*/)",
        )

    audio_output = gr.Audio(label="Generated Speech")

    run_btn = gr.Button("Generate Speech", variant="primary", size="lg")

    device_info = f"**Device:** {DEVICE.upper()}  \n**PyTorch:** {torch.__version__}"
    if DEVICE == "mps":
        device_info += f"  \n**MPS available:** {'Yes' if torch.backends.mps.is_available() else 'No'}"
    elif DEVICE == "cuda":
        device_info += f"  \n**CUDA:** {torch.cuda.get_device_name(0)}"
    gr.Markdown(device_info)

    run_btn.click(
        fn=generate_tts_audio,
        inputs=[text, ref_wav, exaggeration, cfg_weight, chunk_size, seed_num, temp, sentence_gap, debug_mode, model_type],
        outputs=[audio_output],
        show_progress="full",
    )

    gr.Examples(
        examples=[
            ["""It is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a wife.
However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of someone or other of their daughters.
“My dear Mr. Bennet,” said his lady to him one day, “have you heard that Netherfield Park is let at last?”"""],
            ["The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet."],
            [
                "Welcome to the future of voice synthesis! With Chatterbox, you can clone any voice in seconds. "
                "The technology uses advanced neural networks to capture the unique characteristics of a speaker's voice. "
                "This includes their tone, accent, speaking rhythm, and emotional expressiveness."
            ],
        ],
        inputs=[text],
        label="Example texts",
    )


def _get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Chatterbox-TTS Web UI")
    parser.add_argument("--listen", action="store_true", help="Listen on all interfaces (LAN-accessible)")
    parser.add_argument("--port", type=int, default=7861, help="Port to listen on (default: 7861)")
    args = parser.parse_args()

    logger.info("Loading turbo model at startup...")
    get_tts_model(turbo=True)
    logger.info("Model ready, launching Gradio UI")

    if args.listen:
        server_name = "0.0.0.0"
        lan_ip = _get_lan_ip()
        url = f"http://{lan_ip}:{args.port}" if lan_ip else f"http://0.0.0.0:{args.port}"
    else:
        server_name = "127.0.0.1"
        url = f"http://127.0.0.1:{args.port}"

    print(f"\n### Open Chatterbox in your browser:\n\n  {url}\n\n###\n")

    demo.launch(
        server_name=server_name,
        server_port=args.port,
        share=False,
        theme=gr.themes.Ocean(),
    )


if __name__ == "__main__":
    main()
