"""
speech_features.py: features for RUNNING SPEECH (reading aloud, conversation).

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

features.py measures one held vowel. Those numbers mean something different in
running speech (pitch is supposed to move, pauses are normal), so running speech
gets its own feature set and its own models. The vowel model is never applied to it.

The 22 features were fixed before looking at any results:
  pitch      median, spread and range (in semitones, so high and low voices compare)
  voice      jitter, shimmer, harmonics-to-noise ratio over voiced speech
  loudness   spread of loudness while speaking
  timing     share of time paused, pauses per minute, mean pause length
  timbre     mean of MFCC 1-12 (c0, overall energy, is left out: it follows loudness)
"""

import numpy as np
import parselmouth
from parselmouth.praat import call

SPEECH_SR = 16000
PITCH_FLOOR, PITCH_CEILING = 75.0, 500.0
MIN_PAUSE_S = 0.25          # shorter gaps are normal consonant closures
PAUSE_DB_BELOW = 25         # quieter than this below the loud parts = not speaking

PROSODY = ["f0_median_hz", "f0_sd_semitones", "f0_range_semitones"]
VOICE = ["jitter_local", "shimmer_local", "hnr_db"]
LOUDNESS = ["loudness_sd_db"]
TIMING = ["pause_fraction", "pauses_per_min", "mean_pause_s"]
MFCCS = [f"mfcc{i}_mean" for i in range(1, 13)]
SPEECH_COLUMNS = PROSODY + VOICE + LOUDNESS + TIMING + MFCCS


def extract_speech_features(source) -> dict:
    """One row of SPEECH_COLUMNS for a recording of reading or conversation."""
    snd = source if isinstance(source, parselmouth.Sound) else parselmouth.Sound(str(source))
    snd = snd.convert_to_mono()
    if snd.sampling_frequency != SPEECH_SR:
        snd = snd.resample(SPEECH_SR)
    peak = np.abs(snd.values).max()
    if peak > 0:
        snd = parselmouth.Sound(snd.values / peak, sampling_frequency=SPEECH_SR)
    out = dict.fromkeys(SPEECH_COLUMNS, np.nan)

    # Speaking vs pausing, from loudness in 10 ms steps.
    inten = snd.to_intensity(minimum_pitch=PITCH_FLOOR, time_step=0.01)
    db = inten.values[0]
    speaking = db > np.percentile(db, 95) - PAUSE_DB_BELOW
    if not speaking.any():
        return out
    first, last = np.flatnonzero(speaking)[[0, -1]]
    inside, inside_db = speaking[first:last + 1], db[first:last + 1]
    edges = np.flatnonzero(np.diff(np.r_[0, (~inside).astype(int), 0]))
    lengths = (edges[1::2] - edges[::2]) * 0.01
    pauses = lengths[lengths >= MIN_PAUSE_S]
    total = len(inside) * 0.01
    out["pause_fraction"] = float(pauses.sum() / total)
    out["pauses_per_min"] = float(len(pauses) / total * 60)
    out["mean_pause_s"] = float(pauses.mean()) if len(pauses) else 0.0
    out["loudness_sd_db"] = float(inside_db[inside].std())

    pitch = snd.to_pitch(pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) < 50:
        return out
    semis = 12 * np.log2(f0 / np.median(f0))
    out["f0_median_hz"] = float(np.median(f0))
    out["f0_sd_semitones"] = float(semis.std())
    out["f0_range_semitones"] = float(np.percentile(semis, 95) - np.percentile(semis, 5))

    try:
        pulses = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
        out["jitter_local"] = float(call(pulses, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        out["shimmer_local"] = float(call([snd, pulses], "Get shimmer (local)",
                                          0, 0, 0.0001, 0.02, 1.3, 1.6))
    except parselmouth.PraatError:
        pass
    hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR,
                                silence_threshold=0.1, periods_per_window=1.0).values
    hnr = hnr[hnr != -200]
    out["hnr_db"] = float(hnr.mean()) if len(hnr) else np.nan

    mfcc = snd.to_mfcc(number_of_coefficients=12).to_array()
    for i in range(1, 13):
        out[f"mfcc{i}_mean"] = float(np.mean(mfcc[i]))
    return out
