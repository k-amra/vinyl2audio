# Optional audio settings

All of these are off by default, and the decoded audio is then the same as before.
After changing one, run `vinyl2audio decode project.toml` again (and `nn-denoise`
after it, if you use it).

## Off-centre correction (`correct_wow`)

`decode` now prints, for every layer:

```
off-centre : 44.7 +- 0.1 px at radius 15110 px -> speed swings +-0.296% once per turn
```

That is how far the groove spiral is from the axis the record was turned on while
photographing, and the speed error it causes. With

```toml
[audio]
correct_wow = true
```

the samples are re-timed to remove it. Nothing happens if the figure is marked
"too uncertain to act on".

* A warped disc also moves the apparent radius once per turn and cannot be told
  apart from this. Listen before keeping it, on a long held note if there is one.
* Below about 0.1% it is unlikely to be audible.

Tested on a simulated off-centre disc (the figure comes out within 5%, the speed
swing drops by more than 85%) and on the three synthetic test discs, which are
centred (0.5 px or less, correctly not acted on). Not tested on a real record.
From the term Fadeyev and Haber (2003) fit; Li et al. (ISMIR 2009) name disc-centre
error as a source of wow.

## Damage-aware click removal (`declick_near_k`)

```toml
[audio]
declick_near_k = 4.0    # threshold next to a detected click, below declick_k
# declick_near_ms = 2.0
```

Scratches and dirt come in clusters. Where the declicker finds a click at
`declick_k`, this lower threshold applies within `declick_near_ms` of it. The idea
of treating damaged regions differently from clean ones is from Kan and Beigi
(arXiv:2609.23164); their classifier is not used.

Measured with `declick_k = 12`, `declick_near_k = 4`, change in SNR:

| test                             | change   |
|----------------------------------|---------:|
| music, simulated loud clicks     |  +1.7 dB |
| music, simulated small clicks    |  +0.5 dB |
| music, simulated scratches       |   0.0 dB |
| music, no damage                 |  -0.8 dB |
| synthetic test disc 1            |  +0.2 dB |
| synthetic test disc 2            |  -0.2 dB |
| synthetic test disc 3            |  -0.3 dB |

The results are mixed, so try it only if you hear clusters of clicks.

## Playback curve (`playback_eq_us`)

Three time constants in microseconds: bass shelf, turnover, treble roll-off. The
default is RIAA, `[3180.0, 318.0, 75.0]`. A third value of 0 means no treble
roll-off. A 45 rpm single is normally RIAA; change this only for a record you know
was cut with another curve. (Thompson et al., arXiv:2606.18615, survey the ways to
make such a filter digital; the one used here is within 0.14 dB of RIAA up to
5.5 kHz.)

## Tone match to a reference (`match-eq`)

```bash
vinyl2audio match-eq project.toml --reference good_release.flac
```

Writes `*_eq.wav` with the long-term average spectrum brought towards that of the
reference, at most 9 dB up or down (`--max-db`), between 1.5 x `highpass_hz` and
0.9 x `lowpass_hz`. The reference should be the same recording from a better
source; with a different one you are copying its tone. It reshapes what is there
and generates nothing. To apply it after the neural denoiser:

```bash
vinyl2audio match-eq project.toml --reference ref.flac --input output/outer_full_mono_best_nn.wav
```

This is the equaliser Moliner et al. (arXiv:2403.18636) start their diffusion
method from. The diffusion part is left out on purpose: it synthesises content that
is not on the record.
