"""
Step 6: is a smaller, simpler model more trustworthy?

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Compares logistic regression on the 18 features (5 voice measures + 13 MFCCs) with one on
the 5 voice measures only (mean pitch, pitch SD, jitter, shimmer, harmonics-to-noise ratio):
  1. Accuracy: same 100 test folds as step 2, plus the step 2 permutation test.
  2. Noise sensitivity: same procedure and the same degraded audio as step 3.
  3. Repeat spread: from step 5 if you have recorded repeat clips. Always also a stand-in:
     each dataset clip with 3+ s of voice is cut into three equal parts, each part is scored
     by models that never heard that speaker, and we see how much the three scores differ.
     The parts share one breath, room and phone, so this is a BEST case, not a real
     repeat-recording result.

A model that always says "0.5" would look perfectly steady, so spread is also given
relative to how much scores differ between speakers.

Outputs: results/step6_small_model.json, models/small_model.joblib
Run:     .venv/bin/python step6_small_model.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import parselmouth
from joblib import Parallel, delayed
from sklearn.utils import resample

from audit import cross_validate, permutation_test
from common import make_model, grouped_folds, N_REPEATS, SEED
from features import extract_features, load_sound, trim_to_voiced, FEATURE_COLUMNS, VOICE_FEATURES
from step1_extract_features import load_metadata
from step3_robustness import N_REPEATS_ROBUST

OUT = Path("results")
SETS = {"full": FEATURE_COLUMNS, "small": VOICE_FEATURES}
MIN_VOICED_FOR_THIRDS = 3.0


def accuracy(df, cols):
    cv, perm = cross_validate(df, cols, N_REPEATS), permutation_test(df, cols, 1000)
    return {"bal_mean": float(cv["bal"].mean()), "bal_sd": float(cv["bal"].std()),
            "bal_p5": float(np.percentile(cv["bal"], 5)), "bal_p95": float(np.percentile(cv["bal"], 95)),
            "acc_mean": float(cv["acc"].mean()), "acc_sd": float(cv["acc"].std()),
            "p_bal": perm["p_bal"], "p_acc": perm["p_acc"]}


def noise_sensitivity(cols):
    """Step 3's test for one feature set: train clean, score held-out speakers degraded."""
    deg = pd.read_csv(OUT / "step3_degraded_features.csv")
    ids = deg[deg.condition == "clean"].sample_id.to_numpy()
    by = {c: d.set_index("sample_id").loc[ids] for c, d in deg.groupby("condition", sort=False)}
    y, Xc = by["clean"].label.to_numpy(), by["clean"][cols].to_numpy(float)
    rows = []
    for rep in range(N_REPEATS_ROBUST):
        for tr, te in grouped_folds(y, ids, rep):
            model = make_model("logreg").fit(Xc[tr], y[tr])
            clean = model.predict_proba(Xc[te])[:, 1]
            for cond, d in by.items():
                X = d[cols].to_numpy(float)[te]
                X = np.where(np.isnan(X), Xc[tr].mean(axis=0), X)
                p = model.predict_proba(X)[:, 1]
                rows.append(pd.DataFrame({"condition": cond, "fold": f"{rep}-{te[0]}", "y": y[te], "p": p,
                                          "change": np.abs(p - clean), "flip": (p >= .5) != (clean >= .5),
                                          "right": (p >= .5) == y[te]}))
    r = pd.concat(rows)
    out = {}
    for cond in by:
        d = r[r.condition == cond]
        out[cond] = {"accuracy": float(d.groupby("fold").right.mean().mean()),
                     "mean_abs_change": float(d.change.mean()), "pct_flipped": float(d.flip.mean() * 100),
                     "healthy_flagged_pct": float((d[d.y == 0].p >= .5).mean() * 100)}
    return out


def thirds(path):
    """Features of three equal parts of the voiced span, or None if the clip is too short."""
    v, _ = trim_to_voiced(load_sound(parselmouth.Sound(str(path))))
    if v.duration < MIN_VOICED_FOR_THIRDS:
        return None
    t = np.linspace(0, v.duration, 4)
    return [extract_features(v.extract_part(a, b, preserve_times=False)) for a, b in zip(t, t[1:])]


def within_clip(df, cols, parts):
    """SD of the three part-scores per speaker, from models that never saw that speaker."""
    X, y, ids = df[cols].to_numpy(float), df.label.to_numpy(), df.sample_id.to_numpy()
    sds, ranges, between = [], [], []
    for rep in range(N_REPEATS):
        means = []
        for tr, te in grouped_folds(y, ids, rep):
            model = make_model("logreg").fit(X[tr], y[tr])
            for i in te:
                if parts[i] is None:
                    continue
                P = np.array([[f[c] for c in cols] for f in parts[i]])
                if np.isnan(P).any():
                    continue
                s = model.predict_proba(P)[:, 1]
                sds.append(s.std(ddof=1)); ranges.append(s.max() - s.min()); means.append(s.mean())
        between.append(np.std(means, ddof=1))
    n = len(sds) // N_REPEATS
    return {"n_speakers": n, "typical_sd": float(np.sqrt(np.mean(np.square(sds)))),
            "mean_range": float(np.mean(ranges)), "between_speaker_sd": float(np.mean(between)),
            "sd_relative_to_between": float(np.sqrt(np.mean(np.square(sds))) / np.mean(between))}


def main():
    df = pd.read_csv(OUT / "features.csv")
    d = df.assign(y=df.label, speaker_id=df.sample_id)
    parts = Parallel(n_jobs=-2)(delayed(thirds)(str(p)) for p in load_metadata().path)
    res = {"description": "Step 6: 18 vs 5 features (research prototype, not a diagnosis)"}
    for name, cols in SETS.items():
        res[name] = {"n_features": len(cols), "accuracy": accuracy(d, cols),
                     "noise": noise_sensitivity(cols), "within_clip": within_clip(df, cols, parts)}

    # Paired comparison on identical folds.
    a, b = (cross_validate(d, SETS[k], N_REPEATS)["bal"].reshape(N_REPEATS, -1).mean(1) for k in ("small", "full"))
    res["small_minus_full"] = {"balanced_accuracy": float((a - b).mean()),
                               "repeats_small_better": int((a > b).sum()), "repeats": N_REPEATS}
    retest = OUT / "step5_retest.json"
    res["repeat_recordings"] = json.loads(retest.read_text()) if retest.is_file() else None
    json.dump(res, open(OUT / "step6_small_model.json", "w"), indent=2)

    # Model for the app: same recipe as step 2 (all speakers + 100 bootstrap copies).
    X, y = df[VOICE_FEATURES].to_numpy(float), df.label.to_numpy()
    boot = [make_model("logreg").fit(*resample(X, y, stratify=y, random_state=SEED + i)) for i in range(100)]
    joblib.dump({"feature_columns": VOICE_FEATURES,
                 "models": {"logreg": {"full": make_model("logreg").fit(X, y), "bootstrap": boot}}},
                "models/small_model.joblib", compress=3)

    f, s = res["full"], res["small"]
    line = lambda t, g, fmt=".3f": print(f"  {t:46s} {g(f):{fmt}}   {g(s):{fmt}}")
    print(f"{'':48s}18 feat 5 feat")
    line("balanced accuracy", lambda r: r["accuracy"]["bal_mean"])
    line("  SD across folds", lambda r: r["accuracy"]["bal_sd"])
    line("  permutation p (balanced accuracy)", lambda r: r["accuracy"]["p_bal"])
    for c in f["noise"]:
        line(f"{c}: accuracy", lambda r: r["noise"][c]["accuracy"])
        line("  mean score change", lambda r: r["noise"][c]["mean_abs_change"])
        line("  % labels flipped", lambda r: r["noise"][c]["pct_flipped"], ".1f")
        line("  % healthy flagged", lambda r: r["noise"][c]["healthy_flagged_pct"], ".1f")
    line(f"within-clip SD ({f['within_clip']['n_speakers']} speakers)", lambda r: r["within_clip"]["typical_sd"])
    line("  mean range of the 3 parts", lambda r: r["within_clip"]["mean_range"])
    line("  relative to between-speaker SD", lambda r: r["within_clip"]["sd_relative_to_between"])
    print(f"  5 minus 18, balanced accuracy: {res['small_minus_full']['balanced_accuracy']:+.3f}, better in "
          f"{res['small_minus_full']['repeats_small_better']}/{N_REPEATS} repeats")
    if res["repeat_recordings"] is None:
        print("  Repeat recordings: none yet (step5_retest.py), so repeat spread is only the stand-in above.")
    saved = pd.read_csv(OUT / "step3_robustness.csv").query("model == 'logreg'").set_index("condition")
    gap = max(abs(saved.loc[c].mean_abs_score_change - f["noise"][c]["mean_abs_change"]) for c in f["noise"])
    print(f"  Check: largest gap to step 3's saved score changes = {gap:.6f}")


if __name__ == "__main__":
    main()
