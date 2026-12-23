"""
Make the app's sample clips: three COMPUTER-GENERATED "ahhh" sounds.

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Nobody's voice is in them. They exist so the app has something to show before a visitor
records, without publishing dataset audio (the figshare page states no license) or
anyone's recording. Their scores say nothing about any person and are not results.

Method: pulses at a slowly drifting pitch, with small random timing and loudness changes,
plus a little breath noise, passed through resonances at typical "ah" formants. The three
clips differ only in random seed and slightly in pitch, like three tries by one speaker.
Run: .venv/bin/python make_sample.py
"""

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

SR = 16000
FORMANTS = [(730, 90), (1090, 110), (2440, 160), (3400, 250)]      # (Hz, bandwidth) for "ah"
CLIPS = {"assets/sample.wav": (1, 150.0), "assets/sample_2.wav": (2, 147.0), "assets/sample_3.wav": (3, 154.0)}


def vowel(seed: int, f0: float, seconds: float = 4.0, edge: float = 0.4):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    drift = np.interp(np.arange(n), np.linspace(0, n, 9), rng.normal(0, 0.012, 9))
    src, t = np.zeros(n), 0.0
    while t < n - 2:
        i = int(t)
        amp = 1 + rng.normal(0, 0.05)
        src[i] += amp * (1 - (t - i)); src[i + 1] += amp * (t - i)
        t += SR / (f0 * (1 + drift[i])) * (1 + rng.normal(0, 0.004))
    src = lfilter([1], [1, -0.96], src)                 # voice-like downward tilt
    src += rng.normal(0, 0.035, n)                      # breath
    x = src
    for f, bw in FORMANTS:
        r = np.exp(-np.pi * bw / SR)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
    ramp = int(0.08 * SR)
    x[:ramp] *= np.linspace(0, 1, ramp); x[-ramp:] *= np.linspace(1, 0, ramp)
    x = np.pad(0.6 * x / np.abs(x).max(), int(edge * SR))
    return x + rng.normal(0, 0.0004, len(x))            # quiet room


def main():
    for path, (seed, f0) in CLIPS.items():
        sf.write(path, vowel(seed, f0), SR, subtype="PCM_16")
        print("wrote", path)


if __name__ == "__main__":
    main()
