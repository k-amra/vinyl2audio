# Neural denoiser (optional)

`vinyl2audio nn-denoise` runs the two-stage U-Net of Moliner and Valimäki
(*A Two-Stage U-Net for High-Fidelity Denoising of Historical Recordings*,
arXiv:2202.08702) on the decoded audio. The pipeline does not change: it writes
extra `*_nn.wav` files next to the originals.

## Setup

In the Python environment that runs `vinyl2audio`:

```bash
pip install tensorflow-cpu tf-keras
```

Then fetch the model code and weights (about 290 MB unpacked), outside this repository:

```bash
git clone https://github.com/eloimoliner/denoising-historical-recordings
cd denoising-historical-recordings
git checkout 114fce7c849c5c5ed9c1c69bdb1610a5b949796b
curl -LO https://github.com/eloimoliner/denoising-historical-recordings/releases/download/v0.0/checkpoint.zip
echo "964cda73631a60ca09def2640f71b48e97f3e3fee9a6bcaf4827dc1f91030ac9  checkpoint.zip" | sha256sum -c
unzip checkpoint.zip -d experiments/trained_model
```

On macOS use `shasum -a 256 -c` instead of `sha256sum -c`.

Its own `requirements.txt` pins TensorFlow 2.3 and is not needed. Tested with
Python 3.13, TensorFlow 2.22.1 and tf-keras 2.22.0.

`nn-denoise` runs `unet.py` from that folder, so point it only at a checkout you trust.

## Use

```bash
vinyl2audio decode project.toml
vinyl2audio nn-denoise project.toml --model /path/to/denoising-historical-recordings
vinyl2audio report project.toml
```

This reads `<layer>_full_mono_best_nodenoise.wav` and writes
`<layer>_full_mono_best_nn.wav`. In the report it is under "Other versions".
`decode` removes a layer's old WAVs, so run `nn-denoise` again after it.

* `--reduce-db 12` leaves what was removed in at -12 dB, if the full result sounds too dry.
* `--input some.wav` denoises any other WAV (repeatable).
* `VINYL2AUDIO_NN_MODEL` can hold the model path in place of `--model`.

## What was measured

Six freely licensed music clips (15 s each, band-limited to 40-5500 Hz) with
*simulated* groove noise; SNR against the clean clip, mean in dB, higher is better.
The "current" column is the built-in denoiser at `denoise_db = 9`.

| input                  | no denoising | current | neural |
|------------------------|-------------:|--------:|-------:|
| clean music            |            - |    19.1 |   41.3 |
| hiss, 10 dB SNR        |         10.4 |    13.6 |   19.3 |
| hiss, 20 dB SNR        |         20.0 |    17.4 |   24.7 |
| crackle and hiss, 15 dB|         15.1 |    15.9 |   22.1 |

On the synthetic test discs (noise from image tracking, content six sine tones),
median segmental SNR went from 14.2 / 13.9 / 15.6 dB with the current denoiser to
15.5 / 15.9 / 17.8 dB with the neural one.

No real record was measured: there is no clean reference for one. Judge it by ear.
