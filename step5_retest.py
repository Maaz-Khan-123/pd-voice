"""
Step 5: repeat-recording study. Does the same person get the same score twice?

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Record yourself saying "ahhh" for 3-5 seconds, many times, and save the clips as:
  assets/retest_same/     same day, same room, same device, same distance
  assets/retest_varied/   change ONE thing at a time: room, device, distance, time of day
Any audio format works. Name them so they sort in the order recorded (01.wav, 02.wav ...).
At least 9 clips per folder is best: three-clip averages use clips 1-3, 4-6, 7-9.

Every clip goes through the same quality check as the app. Clips that fail are listed and
left out. The script reports mean, standard deviation (SD) and range, for single clips and
three-clip averages, for the 18-feature and 5-feature models.

If the clips are independent, averaging three should shrink the SD to about SD / 1.73.

Outputs: results/step5_retest.json (scores only, no audio or file names). It is only
         written when there are clips to score.
Run:     .venv/bin/python step5_retest.py
"""

import argparse
import json
from datetime import date
from pathlib import Path

import parselmouth

from audio_tools import convert_to_wav, memory_tempdir
from features import extract_features
from quality import check_quality
from scoring import score_range, spread, group_averages, MODEL_LABELS

EXT = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".aac", ".mp4", ".opus"}
FOLDERS = {"same": "Same conditions", "varied": "Varied conditions"}


def load_clip(path: Path) -> parselmouth.Sound:
    """Same conversion as the app: ffmpeg to mono WAV."""
    with memory_tempdir() as tmp:
        return parselmouth.Sound(str(convert_to_wav(path, Path(tmp) / "clip.wav")))


def study(folder: Path) -> dict | None:
    clips = sorted(p for p in folder.glob("*") if p.suffix.lower() in EXT) if folder.is_dir() else []
    if not clips:
        return None
    scores, rejected = {m: [] for m in MODEL_LABELS}, []
    for p in clips:
        try:
            snd = load_clip(p)
            q = check_quality(snd)
            s = {m: score_range(extract_features(snd), which=m) for m in MODEL_LABELS} if q.ok else {}
            why = [t for _, t, _ in q.problems]
        except Exception as e:
            s, why = {}, [f"could not be read ({type(e).__name__})"]
        if why or any(v is None for v in s.values()):
            why = why or ["some measurements could not be made"]
            rejected.append(why)
            print(f"  {p.name:24s} left out: {' '.join(why)}")
            continue
        for m, v in s.items():
            scores[m].append(v[0])
        print(f"  {p.name:24s} " + "   ".join(f"{MODEL_LABELS[m]}: {v[0]:.2f}" for m, v in s.items()))
    out = {"n_clips": len(clips), "n_used": len(scores["full"]), "n_rejected": len(rejected), "models": {}}
    for m, v in scores.items():
        out["models"][m] = {"scores": [round(x, 4) for x in v], "single": spread(v),
                            "three_clip": spread(group_averages(v))}
    return out


def show(name, r):
    fmt = lambda v: " n/a" if v is None else f"{v:.2f}"
    print(f"\n{name}: {r['n_used']} of {r['n_clips']} clips scored")
    for m, x in r["models"].items():
        for key, label in (("single", "single clips"), ("three_clip", "three-clip averages")):
            s = x[key]
            print(f"  {MODEL_LABELS[m]:12s} {label:20s} n = {s['n']:2d}  mean {fmt(s['mean'])}  "
                  f"SD {fmt(s['sd'])}  range {fmt(s['min'])}-{fmt(s['max'])}")
    n = r["models"]["full"]["three_clip"]["n"]
    if n < 3:
        print(f"  Only {n} three-clip average(s): too few to judge their spread. "
              "9 or more usable clips are needed for a first look.")


def main():
    ap = argparse.ArgumentParser(description="Repeat-recording study. Research prototype, not a diagnosis.")
    ap.add_argument("--root", default="assets", help="folder holding retest_same/ and retest_varied/")
    ap.add_argument("--out", default="results/step5_retest.json")
    a = ap.parse_args()
    res = {}
    for key, name in FOLDERS.items():
        folder = Path(a.root) / f"retest_{key}"
        print(f"\n{folder}")
        r = study(folder)
        if r is None:
            print("  No recordings yet.")
            continue
        res[key] = r
        show(name, r)
    if not res:
        print("\nNothing to score, so no results were written. See the top of this file for "
              "how to record the clips.")
        return
    Path(a.out).write_text(json.dumps({"date": date.today().isoformat(), **res}, indent=2))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
