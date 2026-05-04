from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import pytest

from chatterbox_app.generate import generate_speech


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.sr = 24000
    model.generate.return_value = torch.randn(1, 24000)
    return model


@pytest.fixture
def mock_get_model(mock_model):
    with patch("chatterbox_app.generate.get_tts_model", return_value=mock_model) as m:
        yield m


class TestGenerateSpeech:
    def test_single_chunk_output(self, mock_get_model, mock_model, tmp_path):
        out = tmp_path / "test.wav"
        result = generate_speech("Hello world.", output_path=str(out))
        assert result == out
        assert out.exists()
        mock_model.generate.assert_called_once()

    def test_multi_chunk_concatenation(self, mock_get_model, mock_model, tmp_path):
        out = tmp_path / "multi.wav"
        long_text = "First sentence is here. " * 20
        result = generate_speech(long_text, chunk_size=50, output_path=str(out))
        assert out.exists()
        assert mock_model.generate.call_count > 1

    def test_default_output_has_slug(self, mock_get_model, mock_model, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        result = generate_speech("Mary had a little lamb.")
        assert "mary_had_a" in result.name
        assert result.name.startswith("tts_")
        assert result.name.endswith(".wav")

    def test_seed_is_applied(self, mock_get_model, mock_model, tmp_path):
        out = tmp_path / "seeded.wav"
        with patch("chatterbox_app.generate.set_seed") as mock_seed:
            generate_speech("Test.", seed=42, output_path=str(out))
            mock_seed.assert_called_once_with(42)

    def test_seed_zero_skips_set_seed(self, mock_get_model, mock_model, tmp_path):
        out = tmp_path / "unseeded.wav"
        with patch("chatterbox_app.generate.set_seed") as mock_seed:
            generate_speech("Test.", seed=0, output_path=str(out))
            mock_seed.assert_not_called()

    def test_generation_params_forwarded(self, mock_get_model, mock_model, tmp_path):
        out = tmp_path / "params.wav"
        generate_speech(
            "Test.",
            audio_prompt_path="/some/voice.wav",
            exaggeration=1.5,
            temperature=0.3,
            cfg_weight=0.8,
            output_path=str(out),
        )
        call_kwargs = mock_model.generate.call_args.kwargs
        assert call_kwargs["audio_prompt_path"] == "/some/voice.wav"
        assert call_kwargs["exaggeration"] == 1.5
        assert call_kwargs["temperature"] == 0.3
        assert call_kwargs["cfg_weight"] == 0.8

    def test_multi_chunk_silence_gap(self, mock_get_model, mock_model, tmp_path):
        mock_model.generate.return_value = torch.randn(1, 2400)
        out = tmp_path / "gap.wav"
        text = "One. Two. Three. Four. Five. Six. Seven. Eight."
        generate_speech(text, chunk_size=15, output_path=str(out))

        import torchaudio
        wav, sr = torchaudio.load(str(out))
        n_chunks = mock_model.generate.call_count
        expected_silence = int(0.3 * 24000) * (n_chunks - 1)
        expected_audio = 2400 * n_chunks
        assert wav.shape[1] == expected_audio + expected_silence

    def test_mid_sentence_split_no_gap(self, mock_get_model, mock_model, tmp_path):
        mock_model.generate.return_value = torch.randn(1, 2400)
        out = tmp_path / "nogap.wav"
        text = "One thing, another thing, yet another thing, and the final thing"
        generate_speech(text, chunk_size=40, output_path=str(out))

        from chatterbox_app.text import split_text_into_chunks, SplitType
        chunk_pairs = split_text_into_chunks(text, 40)
        n_chunks = len(chunk_pairs)
        assert n_chunks > 1
        assert all(st == SplitType.MID_SENTENCE for _, st in chunk_pairs[1:])

        import torchaudio
        wav, sr = torchaudio.load(str(out))
        assert wav.shape[1] == 2400 * n_chunks

    def test_custom_sentence_gap(self, mock_get_model, mock_model, tmp_path):
        mock_model.generate.return_value = torch.randn(1, 2400)
        out = tmp_path / "custom_gap.wav"
        text = "One. Two. Three. Four. Five. Six. Seven. Eight."
        generate_speech(text, chunk_size=15, sentence_gap=0.5, output_path=str(out))

        import torchaudio
        wav, sr = torchaudio.load(str(out))
        n_chunks = mock_model.generate.call_count
        expected_silence = int(0.5 * 24000) * (n_chunks - 1)
        expected_audio = 2400 * n_chunks
        assert wav.shape[1] == expected_audio + expected_silence

    def test_zero_sentence_gap(self, mock_get_model, mock_model, tmp_path):
        mock_model.generate.return_value = torch.randn(1, 2400)
        out = tmp_path / "zero_gap.wav"
        text = "One. Two. Three. Four. Five. Six. Seven. Eight."
        generate_speech(text, chunk_size=15, sentence_gap=0.0, output_path=str(out))

        import torchaudio
        wav, sr = torchaudio.load(str(out))
        n_chunks = mock_model.generate.call_count
        assert wav.shape[1] == 2400 * n_chunks
