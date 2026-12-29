import os

import numpy as np
import pytest
import soundfile as sf

from vinyl2audio import cli
from vinyl2audio.audio import nn_denoise as nn

SR = 48000


def _tone(seconds, hz=440.0, amp=0.3):
    return amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)


@pytest.mark.parametrize("seconds", [0.3, 4.5, 5.0, 12.3])
def test_segments_join_without_seams(seconds):
    x = _tone(seconds)
    y = nn.denoise_audio(x, SR, lambda s: s.copy())  # a network that changes nothing
    assert len(y) == len(x)
    assert np.abs(y - x)[200:-200].max() < 2e-3  # only the resampling to 44.1 kHz and back


def test_level_is_matched_and_restored():
    seen = []

    def net(segment):
        seen.append(float(np.sqrt(np.mean(segment ** 2))))
        return 0.5 * segment

    quiet = _tone(9.0, amp=0.002)
    y = nn.denoise_audio(quiet, SR, net)
    assert abs(max(seen) - nn.LEVEL_RMS) < 0.01
    assert np.allclose(y[500:-500], 0.5 * quiet[500:-500], atol=1e-5)


def test_reduce_db_keeps_part_of_what_was_removed():
    x = _tone(2.0)
    y = nn.denoise_audio(x, SR, lambda s: np.zeros_like(s), reduce_db=20.0)
    assert np.allclose(y, 0.1 * x, atol=1e-6)


def test_silence_is_left_alone():
    assert not nn.denoise_audio(np.zeros(SR), SR, lambda s: s + 1).any()


def _project(tmp_path):
    (tmp_path / "project.toml").write_text('[[layers]]\nname="outer"\nframe_range=[1,2]\n')
    (tmp_path / "output").mkdir()
    return tmp_path / "project.toml"


def test_command_writes_nn_file(tmp_path, monkeypatch):
    toml = _project(tmp_path)
    src = tmp_path / "output" / "outer_full_mono_best_nodenoise.wav"
    sf.write(src, _tone(1.0), SR, subtype="PCM_24")
    monkeypatch.setattr(nn, "load_net", lambda model: (lambda s: 0.5 * s))
    assert cli.main(["nn-denoise", str(toml), "--model", "x"]) == 0
    out, sr = sf.read(tmp_path / "output" / "outer_full_mono_best_nn.wav")
    assert sr == SR and len(out) == SR
    assert abs(np.abs(out).max() - 0.15) < 0.01


def test_command_explains_what_is_missing(tmp_path, capsys, monkeypatch):
    toml = _project(tmp_path)
    monkeypatch.delenv("VINYL2AUDIO_NN_MODEL", raising=False)
    assert cli.main(["nn-denoise", str(toml)]) == 1
    assert "run decode first" in capsys.readouterr().err
    sf.write(tmp_path / "output" / "outer_full_mono_best_nodenoise.wav", _tone(1.0), SR)
    assert cli.main(["nn-denoise", str(toml)]) == 1
    assert "--model" in capsys.readouterr().err
    assert cli.main(["nn-denoise", str(toml), "--model", str(tmp_path)]) == 1
    assert "no model in" in capsys.readouterr().err


@pytest.mark.skipif(not os.environ.get("VINYL2AUDIO_NN_MODEL"), reason="set VINYL2AUDIO_NN_MODEL to test the real model")
def test_real_model_removes_noise():
    net = nn.load_net(os.environ["VINYL2AUDIO_NN_MODEL"])
    t = np.arange(8 * SR) / SR
    # notes that start and stop, as in music; a constant tone would look like hum
    clean = 0.2 * np.sin(2 * np.pi * np.where((t % 1.0) < 0.5, 440.0, 660.0) * t) * np.minimum(1, 10 * (t % 0.5))
    noisy = clean + 0.03 * np.random.default_rng(0).standard_normal(len(t))
    out = nn.denoise_audio(noisy, SR, net)
    assert np.mean((out - clean) ** 2) < 0.25 * np.mean((noisy - clean) ** 2)
