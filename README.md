# sox-effects

Apply [SoX](https://sox.sourceforge.net/) audio effects (pitch, reverb, tempo, gain, …) directly to arrays from
NumPy, PyTorch, JAX, or any library that supports DLPack or the buffer protocol. It has no Python dependencies,
and replaces `torchaudio.sox_effects.apply_effects_tensor`, which was removed from torchaudio.

## Installation

```sh
pip install sox-effects
```

You'll also need the SoX library on your system:

```sh
apt install sox          # Debian / Ubuntu
dnf install sox          # Fedora / RHEL
apk add sox              # Alpine
brew install sox         # macOS
```

sox-effects only needs the library (`libsox3`, or `libsox-ng3` on Ubuntu >= 26.04, if you want to skip the CLI).
Both the original SoX (14.4.x) and its fork [sox_ng](https://codeberg.org/sox_ng/sox_ng), which Ubuntu installs as
`sox` since 26.04, are supported.

It works with Python >= 3.12, on Linux and macOS.

## Quick start

```python
import numpy as np
import sox_effects

wav = np.random.randn(2, 16000).astype(np.float32) * 0.1  # (channels, time), float32, CPU
out, sr = sox_effects.apply_effects(
    wav, 16000, [["gain", "-n"], ["pitch", "200"], ["reverb", "50"], ["rate", "16000"]]
)
sox_effects.effect_names()  # list the available effects
```

Effects and their arguments are the same as on the `sox` command line. The output comes back in the same
library as the input (a torch tensor in, a torch tensor out), without copies at the boundaries.
For `(time, channels)` arrays, pass `channels_first=False`.

### Random augmentation

`EffectChain` lets you build a chain of effects step by step. Every SoX effect is available as a
method, and any argument given as a function is re-drawn each time you call `apply`:

```python
import random
from sox_effects import EffectChain

chain = EffectChain().pitch("-q", lambda: random.randint(-300, 300)).rate(16000).reverb(50).channels(1)
out, sr = chain.apply(wav, 16000)
```

## Good to know

- **Inputs are strict.** Arrays must be 2D, float32 and on the CPU: anything else raises an error.
  SoX effects aren't differentiable, so torch tensors that require grad are rejected too: call
  `.detach()` first (no copy) to cut the gradient explicitly. Dataset tensors used for augmentation
  don't require grad, so this only concerns outputs of a network.
- **Keep values in [-1, 1].** SoX silently clips anything outside this range, including what an
  effect pushes past full scale (e.g. `gain +10`). Use `["gain", "-n"]` or `vol` to stay safe.
- **The output may change shape.** `speed`, `pitch` and `tempo` change the length, and `speed` and
  `pitch` also change the sample rate: add `["rate", "<sr>"]` to get back to your rate. `reverb`
  turns mono into stereo: add `["channels", "1"]`. Nothing is added for you, so with a
  `DataLoader` you may need to crop/pad or use a custom `collate_fn`.
- **Always pass arguments.** SoX's defaults aren't always sensible: `["tempo"]` on its own never
  returns.
- **Go faster with `-q`.** For augmentation, quick mode trades a little quality for speed:
  `["pitch", "-q", "200"]`, `["tempo", "-q", "1.1"]`, `["rate", "-q", "16000"]` (the latter can
  alias). Put `-q` before the effect's other arguments.
- **Parallelism.** Threads run in parallel, but `DataLoader` worker processes are the safer choice.
  With `spawn`/`forkserver` workers, use regular functions instead of lambdas in an `EffectChain`
  (lambdas can't be pickled).
- **Noise is the same in every process.** SoX's noise generator always starts from the same state, so
  `DataLoader` workers all draw the same noise with `synth` (e.g. `whitenoise`), and so does every new run.
  For random noise, add it with your array library instead.
- Effects that read or write files (`spectrogram`, `noiseprof`, `noisered`, `splice`) aren't supported.

## Available effects

The effects come from the SoX library loaded at run time, so `sox_effects.effect_names()` is the authoritative list
for your system. Effects marked *optional* are only there if the library was built with them. Descriptions are
summarised from the SoX and sox_ng manuals; see them for the arguments.

<details>
<summary>SoX 14.4.2 (latest release of the original SoX): 60 effects</summary>

| Effect | Description |
|---|---|
| `allpass` | Two-pole all-pass filter: changes the phase around a frequency, not the amplitude. |
| `band` | Band-pass filter with a logarithmic roll-off, tuned for pitched audio (`-n` for noise). |
| `bandpass` | Two-pole Butterworth band-pass filter. |
| `bandreject` | Two-pole Butterworth band-reject (notch) filter. |
| `bass` | Boost or cut the low frequencies (shelving tone control). |
| `bend` | Bend the pitch by given amounts over given time ranges. |
| `biquad` | Biquad IIR filter with explicit coefficients. |
| `channels` | Change the number of channels (mixing or duplicating). |
| `chorus` | Chorus: adds delayed, modulated copies of the signal. |
| `compand` | Compress or expand the dynamic range. |
| `contrast` | Make the audio sound louder, similar to compression. |
| `dcshift` | Add (or remove) a DC offset. |
| `deemph` | CD (IEC 60908) de-emphasis, a treble-cut shelving filter (44.1 or 48 kHz). |
| `delay` | Delay channels so that they start at given positions. |
| `dither` | Add dither noise to mask quantisation distortion. |
| `downsample` | Keep one sample out of every *factor*, without anti-alias filtering. |
| `earwax` | Headphone cues for 44.1 kHz stereo, moving the stereo image out of the head. |
| `echo` | Add echoes. |
| `echos` | Add a sequence of echoes. |
| `equalizer` | Two-pole peaking EQ: boost or cut around a frequency. |
| `fade` | Fade in and/or out (linear, logarithmic, sine, ...). |
| `fir` | FIR filter with given coefficients (inline or from a file). |
| `flanger` | Flanging effect. |
| `gain` | Gain in dB, with options to normalise (`-n`), limit, or keep headroom. |
| `highpass` | High-pass filter, single- or double-pole. |
| `hilbert` | Hilbert transform filter (90° phase shift). |
| `ladspa` | Run a LADSPA plugin. *Optional at build time.* |
| `loudness` | Gain with ISO 226 equal-loudness equalisation. |
| `lowpass` | Low-pass filter, single- or double-pole. |
| `mcompand` | Multi-band compander. |
| `norm` | Normalise to a peak level (alias for `gain -n`). |
| `oops` | Out Of Phase Stereo: twin mono from left − right ("karaoke" vocal removal). |
| `overdrive` | Non-linear distortion. |
| `pad` | Insert silence at the start, the end, or given positions. |
| `phaser` | Phaser effect. |
| `pitch` | Change the pitch, keeping the tempo. |
| `rate` | Resample to a new sample rate, with selectable quality. |
| `remix` | Select, mix and reorder channels. |
| `repeat` | Repeat the audio a number of times. |
| `reverb` | Add reverberation. |
| `reverse` | Reverse the audio. |
| `riaa` | RIAA vinyl playback equalisation (44.1, 48, 88.2 or 96 kHz). |
| `silence` | Remove silence at the start, the end, or throughout. |
| `sinc` | Kaiser-windowed sinc low-pass, high-pass, band-pass or band-reject filter. |
| `speed` | Change the speed: pitch and tempo together. |
| `stat` | Print time and frequency statistics on stderr; the audio is unchanged. |
| `stats` | Print per-channel statistics on stderr; the audio is unchanged. |
| `stretch` | Change the duration, keeping the pitch (simpler than `tempo`). |
| `swap` | Swap pairs of channels. |
| `synth` | Generate tones or noise, or mix or modulate the audio with them. |
| `tempo` | Change the tempo, keeping the pitch (WSOLA). |
| `treble` | Boost or cut the high frequencies (shelving tone control). |
| `tremolo` | Tremolo (low-frequency amplitude modulation). |
| `trim` | Keep or cut portions of the audio at given positions. |
| `upsample` | Insert zeros between samples (integer factor), without filtering. |
| `vad` | Voice activity detection: trims silence and background noise before the speech. |
| `vol` | Change the volume (amplitude, power or dB), with an optional limiter. |

These are in SoX 14.4.2 but not in its manual:

| Effect | Description |
|---|---|
| `divide` | Divide each channel by the first one. *Experimental* (removed in sox_ng). |
| `firfit` | Filter whose frequency response follows a spline through frequency/gain points. |
| `speexdsp` | Speex automatic gain control, denoising and dereverberation. *Optional at build time.* |

</details>

<details>
<summary><a href="https://codeberg.org/sox_ng/sox_ng">sox_ng</a> 14.9.0.2 (latest release): 65 effects</summary>

sox_ng has all the SoX effects above except `divide`, plus:

| Effect | Description |
|---|---|
| `centercut` | Move the centre of a stereo signal into a third channel (2 → 3 channels). |
| `dolbyb` | Dolby B noise-reduction decoding or encoding. *Optional at build time.* |
| `dop` | DSD over PCM: pack 1-bit DSD into 24-bit PCM samples. |
| `saturation` | Saturation, from subtle warmth to fuzz (tanh, sqrt or diode). |
| `sdm` | 1-bit sigma-delta modulator producing DSD. |
| `softvol` | Volume multiplier, automatically reduced to avoid clipping. |

</details>

## Troubleshooting

`import sox_effects` always works; the SoX library is only loaded on the first call. If it can't be
found, install it as shown above, or point `LIBSOX_PATH` to the library file (e.g.
`libsox.so.3`, or `libsox_ng.so.3`, `.so.4` or `.so.5` for sox_ng, depending on its version). The error message
lists the files that were tried, and the library's version if it was found but isn't supported.

## Development

The extension is built with [nanobind](https://github.com/wjakob/nanobind) and
[scikit-build-core](https://github.com/scikit-build/scikit-build-core). Building from source only needs the
`sox.h` header, which is looked up in `$SOX_ROOT/include`, next to the `sox` executable on your `PATH`, or in
`/usr`, `/usr/local` and `/opt/homebrew` (as `include/sox.h` or `include/sox/sox.h`).

```sh
uv run --group test pytest    # or: pip install . --group test && pytest
```

The tests run against NumPy, PyTorch and JAX, which are test dependencies only.

The extension uses the Python stable ABI, so a single build works across all Python versions >= 3.12.

## License

sox-effects is released under the MIT License. It builds on the approach from
[torchaudio](https://github.com/pytorch/audio) (BSD 2-Clause License) and
[WavAugment](https://github.com/facebookresearch/WavAugment) (MIT License).
