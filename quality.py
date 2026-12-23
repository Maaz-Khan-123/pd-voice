"""
quality.py: is this recording good enough to measure? Used by the app and the
repeat-recording study, so both apply exactly the same rules.

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

A clip that fails any check gets NO score, only advice on what to fix.

Where the limits come from: every figshare clip was measured clean, with added
noise (30 to 5 dB SNR) and with artificial clipping (2x and 4x gain). Each limit
sits between the clean and the damaged clips. They are engineering limits, not
clinical ones. Run `python quality.py` to see how many dataset clips fail each one.

Known drawback: a hoarse, breathy or unsteady VOICE can look like a bad RECORDING.
These checks can therefore reject real voices, possibly more often in people whose
voice is affected by illness. That is a limitation, not a finding about the speaker.
"""

from dataclasses import dataclass, field

import numpy as np
import parselmouth

from features import load_sound, trim_to_voiced, PITCH_FLOOR, PITCH_CEILING

MIN_VOICED_S = 2.0        # seconds of voice; 3-5 s is what we ask for
CLIP_LEVEL = 0.99         # a sample this close to the clip's own peak counts as "at the limit"
MAX_CLIPPED = 0.01        # more than 1% of samples at the limit = clipped
MIN_HNR_DB = 10.0         # below this, noise (or a very breathy voice) dominates
MIN_EDGE_SNR_DB = 20.0    # voice level minus background level, when there is background to measure
MIN_EDGE_S = 0.3          # need this much non-voice audio to measure the background
MAX_LEVEL_RANGE_DB = 15.0 # 5th-95th percentile of loudness in the middle of the vowel
MAX_LEVEL_DROP_DB = 15.0  # loudness collapse after the first half-second
OCTAVE_STEP = 0.6         # octaves; a jump this big between neighbouring frames isn't a voice gliding
MAX_OCTAVE_FRAC = 0.02    # share of frames far from the clip's median pitch


@dataclass
class Quality:
    """Result of check_quality(). `problems` is a list of (code, title, advice)."""
    problems: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def _frame_db(x, sr, seconds):
    w = max(int(seconds * sr), 1)
    return np.array([20 * np.log10(np.sqrt(np.mean(x[i:i + w] ** 2)) + 1e-9)
                     for i in range(0, len(x) - w + 1, w)])


def measure_quality(source) -> dict:
    """The raw numbers behind the checks."""
    from audio_tools import level_drop_db
    raw = source if isinstance(source, parselmouth.Sound) else parselmouth.Sound(str(source))
    raw_x = np.abs(raw.convert_to_mono().values[0])
    m = {"clipped_fraction": float(np.mean(raw_x >= CLIP_LEVEL * raw_x.max())) if raw_x.max() > 0 else 0.0}

    snd = load_sound(raw)
    voiced, pitch_all = trim_to_voiced(snd)
    f0 = voiced.to_pitch(pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    step = f0.time_step
    f0 = f0.selected_array["frequency"]
    f0 = f0[f0 > 0]
    m["voiced_s"] = float(len(f0) * step)
    if len(f0) < 5 or pitch_all.selected_array["frequency"].max() <= 0:
        m["voiced_s"] = 0.0
        return m

    # Pitch: jumps between neighbouring voiced frames, and frames far from the median.
    # The first and last 0.1 s are skipped: voices often creak as they start and stop.
    e = int(round(0.1 / step))
    log_f0 = np.log2(f0[e:-e] if len(f0) > 4 * e else f0)
    m["octave_jumps"] = int(np.sum(np.abs(np.diff(log_f0)) > OCTAVE_STEP))
    m["octave_fraction"] = float(np.mean(np.abs(log_f0 - np.median(log_f0)) > OCTAVE_STEP))

    # Loudness of the vowel in 100 ms steps, ignoring the first and last 0.2 s.
    x, sr = voiced.values[0], int(voiced.sampling_frequency)
    db = _frame_db(x, sr, 0.1)
    mid = db[2:-2] if len(db) > 8 else db
    m["level_range_db"] = float(np.percentile(mid, 95) - np.percentile(mid, 5)) if len(mid) else 0.0
    m["level_drop_db"] = level_drop_db(snd)

    hnr = voiced.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR,
                                   silence_threshold=0.1, periods_per_window=1.0).values
    hnr = hnr[hnr != -200]
    m["hnr_db"] = float(hnr.mean()) if len(hnr) else float("nan")

    # Background level: only measurable if there is audio outside the vowel. The
    # dataset clips were trimmed before publication, so most have none.
    v = np.where(pitch_all.selected_array["frequency"] > 0)[0]
    t0, t1 = pitch_all.xs()[v[0]] - 0.1, pitch_all.xs()[v[-1]] + 0.1
    s = snd.values[0]
    edges = [s[:max(int(t0 * sr), 0)], s[int(t1 * sr):]]
    if sum(len(e) for e in edges) >= MIN_EDGE_S * sr:
        edge_db = np.concatenate([_frame_db(e, sr, 0.05) for e in edges])
        if len(edge_db):
            # 20th percentile: the steady background, not a cough or a breath.
            m["edge_snr_db"] = float(np.median(db) - np.percentile(edge_db, 20))
    return m


def check_quality(source) -> Quality:
    """Apply every check. A clip can fail more than one."""
    m = measure_quality(source)
    p = []
    if m["voiced_s"] == 0:
        return Quality([("no_voice", "No voice pitch was detected.",
                         "Say a steady, voiced “ahhh” at a comfortable pitch. Whispering, silence "
                         "or background noise alone can't be measured.")], m)
    if m["voiced_s"] < MIN_VOICED_S:
        p.append(("too_short", f"Too short: only {m['voiced_s']:.1f} s of voice.",
                  f"Hold one “ahhh” for 3-5 seconds (at least {MIN_VOICED_S:.0f} s is needed)."))
    if m["clipped_fraction"] > MAX_CLIPPED:
        p.append(("clipped", f"Clipped: {m['clipped_fraction']:.0%} of the recording is at the "
                             "loudness limit.",
                  "Move further from the microphone, speak a little more softly, or lower the "
                  "input volume."))
    snr = m.get("edge_snr_db", np.inf)
    if m["hnr_db"] < MIN_HNR_DB or snr < MIN_EDGE_SNR_DB:
        what = (f"background only {snr:.0f} dB below the voice" if snr < MIN_EDGE_SNR_DB
                else f"harmonics-to-noise ratio {m['hnr_db']:.0f} dB")
        p.append(("noisy", f"Too noisy: {what}.",
                  "Record in a quieter room, turn off fans and music, and sit 20-30 cm from the "
                  "microphone. A naturally breathy or hoarse voice can also trigger this."))
    if m["level_range_db"] > MAX_LEVEL_RANGE_DB or m["level_drop_db"] > MAX_LEVEL_DROP_DB:
        dropped = m["level_drop_db"] > MAX_LEVEL_DROP_DB
        p.append(("uneven", "Uneven loudness: the volume "
                  + (f"fell by {m['level_drop_db']:.0f} dB after the start." if dropped else
                     f"varied by {m['level_range_db']:.0f} dB."),
                  "Keep the same distance and the same loudness throughout."
                  + (" If you did, your device is probably applying noise suppression: turn off "
                     "“Voice Isolation” or noise cancelling (on macOS: Control Centre, Mic Mode, "
                     "Standard)." if dropped else "")))
    if m["octave_jumps"] > 0 or m["octave_fraction"] > MAX_OCTAVE_FRAC:
        p.append(("octave", "The measured pitch jumps by about an octave.",
                  "Hold one steady note without your voice breaking. If you did, the pitch tracker "
                  "misread the clip; recording again usually fixes it."))
    return Quality(p, m)


PROBLEM_NAMES = {"no_voice": "No voice found", "too_short": "Too short", "clipped": "Clipped",
                 "noisy": "Too noisy", "uneven": "Uneven loudness", "octave": "Octave jumps"}


def main():
    """How many figshare clips would our own checks reject? Saves totals only."""
    import json
    from step1_extract_features import load_metadata
    meta = load_metadata()
    results = [check_quality(p) for p in meta.path]
    out = {"n": {}, "fail_any": {}, "by_check": {}}
    for label, name in ((0, "healthy"), (1, "parkinsons")):
        rs = [r for r, l in zip(results, meta.label) if l == label]
        out["n"][name] = len(rs)
        out["fail_any"][name] = sum(not r.ok for r in rs)
        for code in PROBLEM_NAMES:
            out["by_check"].setdefault(code, {})[name] = sum(
                code in [q[0] for q in r.problems] for r in rs)
    json.dump(out, open("results/quality_dataset.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
