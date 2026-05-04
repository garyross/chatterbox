# Chatterbox-TTS

Local text-to-speech with voice cloning, optimized for Apple Silicon and NVIDIA CUDA GPUs.

Built on [Chatterbox-TTS](https://github.com/resemble-ai/chatterbox) by ResembleAI.

## Quick Start / Total Beginner
### Pre-start
You probably want to install homebrew on the Mac, go to https://brew.sh/ and follow the instructions. 

### After installing `brew`
```bash
brew update
brew install uv
brew install git
```

You installed `uv` because this is a modern tool to help deal with the multiple versions of `python` and various open source bits-and-pieces (dependencies) that exist so that all that is needed is `uv sync` to install, `uv run` to run (see below). `git` obviously to get the files from `github` (remember `git` != `github`)


### Then to install Chatterbox itself
```bash
mkdir -p ~/ai/chatterbox-stuff
cd ~/ai/chatterbox-stuff
git clone https://github.com/garyross/chatterbox.git && cd chatterbox
uv sync
````

### Then to run in a browser
```
cd ~/ai/chatterbox-stuff/chatterbox
uv run python app.py 
```
Go to your browser at `http://127.0.0.1:7861` 
and you're done.

### But here's something cool
You can run, say, a Mac Mini and share with all your local machines
```bash
cd ~/chatterbox-stuff/chatterbox
uv run python app.py --listen
```

Then look careful at the output and you will see like this:
```
### Open Chatterbox in your browser:

  http://192.168.68.xx:7861     # xx will be different for you.

###
```

Then you can go to http://192.168.68.xx:7861 in your browser from *any* computer on the network

## Features

- **GPU acceleration** — MPS on Apple Silicon, CUDA on NVIDIA GPUs, with automatic CPU fallback
- **Voice cloning** from a reference audio file
- **Smart text chunking** splits long text at sentence boundaries for reliable generation
- **CLI and web UI** — use from the terminal or a Gradio interface (CLI = Command Line Interface; Terminal basically)
- **Reproducible** with seed control

## Install (once)

```bash
git clone https://github.com/garyross/chatterbox.git && cd chatterbox
uv sync
```

That's it. Works on both macOS (Apple Silicon) and Linux (NVIDIA CUDA). `uv` handles Python, dependencies, and platform-specific PyTorch wheels automatically.

## Run

```bash
uv run python app.py                 # web UI at http://localhost:7861
uv run python cli.py "Hello world"   # CLI
```

No need to activate an environment — `uv run` handles it every time.

## CLI Usage

```bash
# Basic generation
uv run python cli.py "Hello, this is a test."

# Read text from a file
uv run python cli.py --file inputs/pride-and-prejudice.txt

# Voice cloning with a reference audio file
uv run python cli.py "Hello world" --voice samples/reference.wav

# All options
uv run python cli.py "Hello world" \
    --voice samples/reference.wav \
    --output output.wav \
    --exaggeration 0.5 \
    --temperature 0.5 \
    --cfg-weight 0.5 \
    --chunk-size 400 \
    --seed 42
```

Output files are named with a timestamp and the first three words of the text, e.g. `tts_20260502_170500_mary_had_a.wav`.

## Web UI

```bash
uv run python app.py
```

Opens a Gradio interface at `http://localhost:7861` with:
- Text input with automatic chunking for long passages
- Reference audio upload or microphone recording for voice cloning
- Sliders for exaggeration, CFG/pace, temperature, and chunk size
- Seed control for reproducible output

## Generation Parameters

| Parameter      | Range        | Default   | Description                                              |
|----------------|--------------|-----------|----------------------------------------------------------|
| Exaggeration   | 0.25 - 2.0   | 0.5       | Speech expressiveness. Extreme values can be unstable.   |
| Temperature    | 0.05 - 5.0   | 0.5       | Sampling randomness.                                     |
| CFG/Pace       | 0.2 - 1.0    | 0.5       | Text adherence and pacing.                               |
| Chunk size     | 100 - 400    | 400       | Max characters per chunk for long text.                  |
| Seed           | 0+           | 0         | Random seed (0 = random).                                |


## System Requirements

- **macOS**: 12.0+ (Monterey or later), Apple Silicon (M1/M2/M3/M4)
- **Linux**: NVIDIA GPU with CUDA 13.0+ drivers (tested on RTX 5080)
- Python 3.11
- ~5 GB disk space for model download on first run
- 16 GB RAM recommended (8 GB VRAM minimum for GPU)

## Device Override

Force a specific device:

```bash
CHATTERBOX_DEVICE=cpu uv run python app.py    # force CPU
CHATTERBOX_DEVICE=cuda uv run python app.py   # use CUDA if available
```

## Credits

- [Chatterbox-TTS](https://github.com/resemble-ai/chatterbox) by ResembleAI
