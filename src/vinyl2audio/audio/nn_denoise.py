"""Optional neural denoiser: Moliner & Valimaki two-stage U-Net (ICASSP 2022, arXiv:2202.08702).

The network was trained to remove hiss, clicks and thumps of 78 rpm records from
music. The model code and weights are not part of this package; ``--model`` points
at a clone of https://github.com/eloimoliner/denoising-historical-recordings
(MIT) with the pretrained checkpoint unpacked into ``experiments/trained_model``.
Setup is described in docs/nn_denoise.md.

TensorFlow is imported only when the model is loaded.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import types
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy import signal

from vinyl2audio.io import PipelineError

log = logging.getLogger(__name__)

MODEL_SR = 44100  # the weights only work at this rate
SEGMENT = 5 * MODEL_SR  # training segment length
OVERLAP = MODEL_SR // 2
LEVEL_RMS = 0.05  # level the signal is brought to before the network

# the network settings the published checkpoint was trained with (conf/conf.yaml upstream)
_UNET_ARGS = dict(
    activation="elu", use_csff=False, use_SAM=True, use_cam=False, use_fam=False, use_fencoding=True,
    use_tdf=False, use_alttdfs=False, num_tfc=3, num_stages=3, depth=6, f_dim=1025,
)

Net = Callable[[np.ndarray], np.ndarray]  # one SEGMENT at MODEL_SR in, the denoised segment out


def load_net(model_dir: str | Path) -> Net:
    """Build the U-Net from the upstream checkout and load its pretrained weights."""
    root = Path(model_dir).expanduser()
    code = root / "unet.py"
    weights = root / "experiments" / "trained_model" / "checkpoint"
    if not code.is_file() or not Path(f"{weights}.index").is_file():
        raise PipelineError(
            f"no model in {root}: expected unet.py and experiments/trained_model/checkpoint.index "
            "(see docs/nn_denoise.md)")

    os.environ["TF_USE_LEGACY_KERAS"] = "1"  # the checkpoint predates Keras 3
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        import tf_keras  # noqa: F401  (what TF_USE_LEGACY_KERAS switches to)
    except ImportError as e:
        raise PipelineError(f"nn-denoise needs TensorFlow: pip install tensorflow-cpu tf-keras ({e})") from e

    spec = importlib.util.spec_from_file_location("vinyl2audio_upstream_unet", code)
    unet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unet)
    model = unet.build_model_denoise(unet_args=types.SimpleNamespace(**_UNET_ARGS))
    status = model.load_weights(str(weights))

    def inverse(d):
        window = tf.signal.inverse_stft_window_fn(512, forward_window_fn=tf.signal.hamming_window)
        return tf.signal.inverse_stft(tf.complex(d[..., 0], d[..., 1]), 2048, 512, window_fn=window)

    def net(segment: np.ndarray) -> np.ndarray:
        spec_ = tf.signal.stft(tf.constant(segment, tf.float32), 2048, 512,
                               window_fn=tf.signal.hamming_window, pad_end=True)
        stacked = tf.stack([tf.math.real(spec_), tf.math.imag(spec_)], axis=-1)[None]
        out = inverse(model(stacked, training=False)[0][0]).numpy()[: len(segment)]
        return np.pad(out, (0, len(segment) - len(out)))

    net(np.zeros(SEGMENT))  # weights are restored on the first call
    try:
        status.assert_consumed()  # a mismatch would otherwise pass silently
    except AssertionError as e:
        raise PipelineError(f"the checkpoint in {root} does not fit its unet.py: {e}") from e
    return net


def _in_segments(x: np.ndarray, net: Net) -> np.ndarray:
    """Run `net` over x in overlapping segments and cross-fade the joins."""
    out, weight = np.zeros(len(x)), np.zeros(len(x))
    ramp = np.linspace(0.0, 1.0, OVERLAP + 2)[1:-1]
    fade = np.ones(SEGMENT)
    fade[:OVERLAP], fade[-OVERLAP:] = ramp, ramp[::-1]
    start = -OVERLAP  # so that the very first samples are not at a segment edge
    while start < len(x):
        a, b = max(start, 0), min(start + SEGMENT, len(x))
        buf = np.zeros(SEGMENT)
        buf[a - start:b - start] = x[a:b]
        y = net(buf)
        out[a:b] += (y * fade)[a - start:b - start]
        weight[a:b] += fade[a - start:b - start]
        start += SEGMENT - OVERLAP
    return out / np.maximum(weight, 1e-9)


def denoise_audio(x: np.ndarray, sr: int, net: Net, reduce_db: float | None = None) -> np.ndarray:
    """
    Denoise a mono signal. `reduce_db` limits how far the removed part is turned
    down (e.g. 12 leaves it at -12 dB); None removes all that the network finds.
    """
    x = np.asarray(x, dtype=np.float64)
    ratio = Fraction(MODEL_SR, int(sr))
    low = signal.resample_poly(x, ratio.numerator, ratio.denominator)
    rms = float(np.sqrt(np.mean(low ** 2))) if len(low) else 0.0
    if rms < 1e-6:
        return x.copy()
    gain = LEVEL_RMS / rms
    clean = _in_segments(low * gain, net) / gain
    clean = signal.resample_poly(clean, ratio.denominator, ratio.numerator)[: len(x)]
    clean = np.pad(clean, (0, len(x) - len(clean)))
    if reduce_db is not None:
        clean += 10.0 ** (-abs(reduce_db) / 20.0) * (x - clean)
    return clean


def output_path(src: Path) -> Path:
    """outer_full_mono_best_nodenoise.wav -> outer_full_mono_best_nn.wav"""
    return src.with_name(f"{src.stem.removesuffix('_nodenoise')}_nn.wav")


def denoise_files(sources: list[Path], net: Net, reduce_db: float | None = None) -> list[Path]:
    written = []
    for src in sources:
        data, sr = sf.read(src, dtype="float64", always_2d=True)
        out = np.stack([denoise_audio(data[:, c], sr, net, reduce_db) for c in range(data.shape[1])], axis=1)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.999:
            out *= 0.999 / peak
        dst = output_path(src)
        sf.write(dst, out, sr, subtype="PCM_24")
        log.info("  %s -> %s (%.1f s)", src.name, dst.name, len(out) / sr)
        written.append(dst)
    return written
