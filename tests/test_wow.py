"""The geometry is simulated from scratch: a rigid disc with an off-centre
groove, turned under a fixed camera, unwrapped about a slightly wrong centre."""
import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from vinyl2audio import cli
from vinyl2audio.audio.wow import fit_off_centre, retime

R, R_REF, PITCH, R_MIN = 15000.0, 15000.0, 30.0, 14800.0
H, STEP, TURNS = 6000, 3600, 6
REV = int(round(2 * np.pi * R_REF))
CYCLES = 1350  # of the recorded tone per turn: about 1 kHz at 45 rpm


def _disc(off_px, off_angle=0.7, centres=((4.0, -7.0),), tone_px=1.5, noise_px=0.05):
    """(matrix of tracked walls, registration frames) as the tracker would build them."""
    rng = np.random.default_rng(0)
    g = off_px * np.exp(1j * off_angle)  # groove centre; the turning axis is at 0
    n_frames = int(np.ceil((REV + H) / STEP))
    mat = np.full((TURNS, n_frames * STEP + H), np.nan)
    frames, tx = [], 0.0
    for i in range(n_frames):
        ty = i * STEP
        turn = np.exp(-1j * ty / R_REF)  # how far the disc has been turned
        cx, cy = centres[i * len(centres) // n_frames]
        c = cx + 1j * cy
        beta = np.arange(H) / R_REF
        local = np.empty((TURNS, H))
        for k in range(TURNS):
            psi = beta + ty / R_REF  # first guess of the lathe angle seen on each row
            for _ in range(4):
                radius = R + PITCH * (k + psi / (2 * np.pi)) + tone_px * np.sin(CYCLES * psi)
                p = turn * (g + radius * np.exp(1j * psi))
                psi += np.angle(np.exp(1j * (beta - np.angle(p - c))))
            local[k] = np.abs(p - c) - R_MIN
        local += noise_px * rng.standard_normal(local.shape)
        old = mat[:, ty:ty + H]
        both = np.isfinite(old)
        if both.any():
            tx = float(np.median((old - local)[both]))
        mat[:, ty:ty + H] = local + tx
        frames.append({"ty": float(ty), "cx": cx, "cy": cy})
    return mat, frames


def _frequency_swing(x):
    """Peak relative change of the tone's frequency over the signal."""
    sos = signal.butter(4, [0.7, 1.3], "bandpass", fs=REV / CYCLES, output="sos")
    phase = np.unwrap(np.angle(signal.hilbert(signal.sosfiltfilt(sos, signal.detrend(x)))))
    smooth = signal.savgol_filter(phase, 4001, 3, deriv=1)[6000:-6000]
    return float(np.ptp(smooth) / 2 / np.mean(smooth))


@pytest.mark.parametrize("off_px", [12.0, 45.0])
def test_finds_the_offset_despite_a_wrong_unwrap_centre(off_px):
    mat, frames = _disc(off_px)
    fit = fit_off_centre([mat], REV, frames, R_MIN)
    assert fit.significant
    assert abs(fit.amp_px - off_px) < 0.05 * off_px + 0.5
    assert abs(fit.radius_px - R) < 200


def test_camera_moved_between_shots():
    mat, frames = _disc(30.0, centres=((4.0, -7.0), (25.0, 40.0)))
    fit = fit_off_centre([mat], REV, frames, R_MIN)
    assert abs(fit.amp_px - 30.0) < 3.0


def test_centred_groove_is_left_alone():
    mat, frames = _disc(0.0)
    fit = fit_off_centre([mat], REV, frames, R_MIN)
    assert fit.amp_px < 1.0


@pytest.mark.parametrize("angle", [0.0, 2.5, -1.3])
def test_retime_removes_the_speed_swing(angle):
    off_px = 45.0
    mat, frames = _disc(off_px, off_angle=angle, noise_px=0.0)
    fit = fit_off_centre([mat], REV, frames, R_MIN)
    wall = mat[2, :REV]
    before = _frequency_swing(wall)
    after = _frequency_swing(retime(wall, np.arange(REV), REV, fit))
    assert before > 0.8 * off_px / R
    assert after < 0.15 * before


def test_decode_with_options(tmp_path):
    """The whole decode stage with every option on, from a tracked matrix and registration."""
    mat, frames = _disc(45.0, tone_px=0.6)
    cache = tmp_path / "cache" / "outer"
    cache.mkdir(parents=True)
    one = lambda v: np.array([v])
    splice = {f"{n}_{s}": one(v) for s in "fr" for n, v in (("dk", 1), ("a", 0.0), ("b", 0.0), ("ov_mid", REV + 3000))}
    np.savez(cache / "full_matrix.npz", mat_fall=mat[:, :REV + 6000], mat_rise=mat[:, :REV + 6000] - 12,
             rev_len=one(REV), rise_ok=one(True), **splice)
    (cache / "registration_global.json").write_text(json.dumps({"r_min": R_MIN, "frames": frames}))

    def peak_spread(audio):
        (tmp_path / "project.toml").write_text(f'[[layers]]\nname="outer"\nframe_range=[1,2]\n[audio]\n{audio}')
        assert cli.main(["decode", str(tmp_path / "project.toml")]) == 0
        x, sr = sf.read(tmp_path / "output" / "outer_full_falling.wav")
        x = x[sr:-sr]
        p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        k = int(np.argmax(p))
        band = slice(k - int(6 * len(x) / sr), k + int(6 * len(x) / sr))  # +-6 Hz round the tone
        hz = np.fft.rfftfreq(len(x), 1 / sr)[band]
        centre = np.sum(hz * p[band]) / p[band].sum()
        return float(np.sqrt(np.sum((hz - centre) ** 2 * p[band]) / p[band].sum()))

    off = peak_spread("denoise_db = 0.0")
    on = peak_spread("denoise_db = 0.0\ncorrect_wow = true\ndeclick_near_k = 4.0")
    assert on < 0.5 * off
