import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from vinyl2audio import cli
from vinyl2audio.audio import match_eq
from vinyl2audio.audio.declick import declick
from vinyl2audio.audio.filters import dsp_chain, make_riaa_sos
from vinyl2audio.settings import load_project

SR, FS = 48000, 95000.0


def _load(tmp_path, audio=""):
    path = tmp_path / "project.toml"
    path.write_text(f'[[layers]]\nname="outer"\nframe_range=[1,2]\n[audio]\n{audio}')
    return load_project(path)


def test_new_settings_are_off_by_default(tmp_path):
    a = _load(tmp_path).audio
    assert a.declick_near_k is None and a.correct_wow is False
    assert a.playback_eq_us == (3180.0, 318.0, 75.0)


def test_playback_curve(tmp_path):
    assert _load(tmp_path, "playback_eq_us = [3180, 318, 100]").audio.playback_eq_us[2] == 100.0
    with pytest.raises(ValueError, match="three time constants"):
        _load(tmp_path, "playback_eq_us = [318, 75]")

    def db(sos, hz):
        return 20 * np.log10(np.abs(signal.sosfreqz(sos, worN=[hz], fs=FS)[1][0]))

    riaa, flat_top = make_riaa_sos(FS), make_riaa_sos(FS, (3180.0, 318.0, 0.0))
    assert abs(db(riaa, 100) - 13.1) < 0.2 and abs(db(riaa, 1000)) < 1e-6
    assert abs(db(flat_top, 1000)) < 1e-6
    assert db(flat_top, 5000) - db(riaa, 5000) > 6  # no treble roll-off


def _clicked():
    """Noise with three loud clicks, each followed by a small one 1 ms later."""
    x = signal.lfilter([1], [1, -0.9], np.random.default_rng(3).standard_normal(48000))
    clicked = x.copy()
    for at in (10000, 20000, 30000):
        clicked[at] += 60.0
        clicked[at + 48] += 6.5 * np.std(x) / 2.3
    return x, clicked


def test_damage_aware_declick_repairs_the_neighbours_too():
    clean, x = _clicked()
    plain, _ = declick(x, SR, 12.0)
    near, _ = declick(x, SR, 12.0, near_k=4.0)
    at = np.array([10048, 20048, 30048])
    assert np.abs(plain - clean)[at].mean() > 2 * np.abs(near - clean)[at].mean()
    far = np.ones(len(x), bool)
    for c in (10000, 20000, 30000):
        far[c - 200:c + 200] = False
    assert np.allclose(plain[far], near[far], rtol=0, atol=1e-9)  # untouched away from damage


def test_defaults_leave_the_chain_unchanged():
    _, x = _clicked()
    a = dsp_chain(x, FS, 40, 5500, 8, True, 5.6)
    b = dsp_chain(x, FS, 40, 5500, 8, True, 5.6, None, 2.0, (3180.0, 318.0, 75.0))
    assert np.allclose(a, b, rtol=0, atol=1e-9)


def _spectrum_db(x):
    f, p = match_eq.average_spectrum(x, SR)
    centres = np.array([150.0, 300, 600, 1200, 2400, 4000])
    return 10 * np.log10(match_eq._third_octave(f, p, centres))


def test_match_eq_restores_a_tilted_spectrum(tmp_path):
    rng = np.random.default_rng(5)
    original = 0.1 * signal.sosfilt(signal.butter(1, 2000, fs=SR, output="sos"), rng.standard_normal(SR * 8))
    tilted = signal.sosfilt(signal.butter(1, 600, fs=SR, output="sos"), original)
    (tmp_path / "output").mkdir()
    sf.write(tmp_path / "output" / "outer_full_mono_best.wav", tilted, SR, subtype="PCM_24")
    sf.write(tmp_path / "ref.wav", original, SR, subtype="PCM_24")
    _load(tmp_path)
    args = ["match-eq", str(tmp_path / "project.toml"), "--reference", str(tmp_path / "ref.wav"), "--max-db", "15"]
    assert cli.main(args) == 0
    out, _ = sf.read(tmp_path / "output" / "outer_full_mono_best_eq.wav")

    def shape_error(y):
        d = _spectrum_db(y) - _spectrum_db(original)
        return np.abs(d - d.mean()).max()

    assert len(out) == len(tilted)
    assert shape_error(tilted) > 5
    assert shape_error(out) < 1.5


def test_match_eq_respects_the_limit():
    x = np.random.default_rng(1).standard_normal(SR * 2)
    dark = signal.sosfilt(signal.butter(4, 300, fs=SR, output="sos"), x)
    _, db = match_eq.matching_curve([(dark, SR)], (x, SR), 60.0, 4950.0, 6.0)
    assert np.abs(db).max() <= 6.0 + 1e-9
