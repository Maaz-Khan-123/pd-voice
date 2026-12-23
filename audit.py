"""
audit.py: can a voice-based Parkinson's score from THIS dataset be trusted?

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Give it a folder of WAV files and a CSV; it writes one self-contained HTML report
that asks whether the voice predicts the label any better than things that have
nothing to do with the voice (how the clip was recorded, or the speaker's age and sex).

    .venv/bin/python audit.py --audio my_wavs --csv my_speakers.csv --out report.html

CSV columns (one row per recording):
    filename     path of the WAV inside the audio folder
    speaker_id   the same ID for every recording of one person
    label        two different values, e.g. HC and PD
    age, sex     optional

Useful options:
    --positive PD        which label is the patient group (guessed for common names)
    --features speech    for reading or conversation (default "vowel": a held "ahhh")
    --permutations 200   fewer shuffles for a quick look (default 1000)
    --age-window 55 80   set the age-matched range yourself instead of searching for it

Method (same settings as step2_train_evaluate.py and step4_covariates.py):
    logistic regression, settings fixed in advance; stratified 5-fold cross-validation
    grouped by speaker, repeated 20 times (100 test folds); permutation test on one
    fixed split, shuffling labels between speakers, never within a speaker.

The report holds totals only: no filenames, speaker IDs or individual ages.
"""

import argparse
import html
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu

from common import make_model, grouped_folds, N_REPEATS, N_SPLITS, SEED, PROTOTYPE_LABEL
from features import extract_features, recording_features, FEATURE_COLUMNS, RECORDING_COLUMNS
from speech_features import extract_speech_features, SPEECH_COLUMNS

POSITIVE_NAMES = {"pd", "pwpd", "parkinson", "parkinsons", "parkinson's", "patient", "case", "1"}
TINY, SMALL = 10, 30            # speakers in the smaller group
N_JOBS = -2                     # all processor cores but one
MIN_GROUP = 4                   # below this, cross-validation is refused
MAX_IMBALANCE = 2.0             # larger group / smaller group
MAX_MEDIAN_AGE_GAP = 3.0        # years, for the age-matched subset
FEATURE_KINDS = {"vowel": (extract_features, FEATURE_COLUMNS),
                 "speech": (extract_speech_features, SPEECH_COLUMNS)}


class AuditError(Exception):
    """A problem with the inputs, explained in plain language."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_table(audio: Path, csv: Path, positive: str | None) -> tuple[pd.DataFrame, str, str]:
    """Read and check the CSV. Returns (table, positive label, other label)."""
    if not csv.is_file():
        raise AuditError(f"CSV not found: {csv}")
    t = pd.read_csv(csv, dtype={"speaker_id": str, "label": str, "filename": str})
    t.columns = [c.strip().lower() for c in t.columns]
    missing = {"filename", "speaker_id", "label"} - set(t.columns)
    if missing:
        raise AuditError(f"The CSV needs these columns: {', '.join(sorted(missing))}.")
    if t[["filename", "speaker_id", "label"]].isna().any().any():
        raise AuditError("Some rows have an empty filename, speaker_id or label.")
    for c in ("filename", "speaker_id", "label"):
        t[c] = t[c].str.strip()
    if t.filename.duplicated().any():
        raise AuditError(f"{t.filename.duplicated().sum()} filename(s) appear more than once.")
    labels = sorted(t.label.unique())
    if len(labels) != 2:
        raise AuditError(f"The label column must hold exactly two values; found {labels}.")
    if positive is None:
        hits = [l for l in labels if l.lower() in POSITIVE_NAMES]
        if len(hits) != 1:
            raise AuditError(f"Which label is the patient group? Add --positive {labels[0]} or "
                             f"--positive {labels[1]}.")
        positive = hits[0]
    if positive not in labels:
        raise AuditError(f"--positive {positive} is not in the label column ({labels}).")
    if (t.groupby("speaker_id").label.nunique() > 1).any():
        raise AuditError("At least one speaker_id has both labels. Each speaker needs one label.")
    t["path"] = [audio / f for f in t.filename]
    gone = [str(p) for p in t.path if not p.is_file()]
    if gone:
        raise AuditError(f"{len(gone)} WAV file(s) in the CSV were not found, e.g. {gone[0]}")
    t["y"] = (t.label == positive).astype(int)
    if "age" in t:
        t["age"] = pd.to_numeric(t.age, errors="coerce")
    if "sex" in t:
        s = t.sex.astype("string").str.strip().str.lower().str[:1]
        t["sex_male"] = s.map({"m": 1.0, "f": 0.0}).astype(float)
    return t, positive, next(l for l in labels if l != positive)


def _measure_one(path, kind):
    """Features of one file, or None if it can't be read or measured."""
    extract, cols = FEATURE_KINDS[kind]
    try:
        f = {**extract(path), **recording_features(path)}
    except Exception:                                         # unreadable or damaged file
        return None
    f = {c: f[c] for c in cols + RECORDING_COLUMNS}
    return f if np.isfinite(list(f.values())).all() else None


def measure(t: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, list[str]]:
    """Measure every recording. Clips that can't be measured are dropped from ALL models."""
    found = Parallel(n_jobs=N_JOBS)(delayed(_measure_one)(str(p), kind) for p in t.path)
    keep = [f is not None for f in found]
    bad = [n for n, k in zip(t.filename, keep) if not k]
    feats = pd.DataFrame([f for f in found if f is not None])
    return pd.concat([t[keep].reset_index(drop=True), feats], axis=1), bad


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def per_speaker(d: pd.DataFrame) -> pd.DataFrame:
    return d.drop_duplicates("speaker_id")


def n_splits_for(d: pd.DataFrame) -> int:
    return int(min(N_SPLITS, per_speaker(d).y.value_counts().min()))


def balanced(pred, truth) -> float:
    """Mean of sensitivity and specificity. NaN if the fold holds only one group."""
    if truth.min() == truth.max():
        return np.nan
    return float((np.mean(pred[truth == 1] == 1) + np.mean(pred[truth == 0] == 0)) / 2)


def cross_validate(d, cols, repeats) -> dict:
    X, y, g, k = d[cols].to_numpy(float), d.y.to_numpy(), d.speaker_id.to_numpy(), n_splits_for(d)
    acc, bal = [], []
    for rep in range(repeats):
        for tr, te in grouped_folds(y, g, rep, k):
            pred = make_model("logreg").fit(X[tr], y[tr]).predict(X[te])
            acc.append(np.mean(pred == y[te]))
            bal.append(balanced(pred, y[te]))
    return {"acc": np.array(acc), "bal": np.array(bal)}


def one_split(X, y, g, k) -> tuple[float, float]:
    pred = np.zeros(len(y), int)
    for tr, te in grouped_folds(y, g, 0, k):
        pred[te] = make_model("logreg").fit(X[tr], y[tr]).predict(X[te])
    return float(np.mean(pred == y)), balanced(pred, y)


def permutation_test(d, cols, n_perm) -> dict:
    """How often do models trained on shuffled labels match the real one?"""
    X, y, g, k = d[cols].to_numpy(float), d.y.to_numpy(), d.speaker_id.to_numpy(), n_splits_for(d)
    acc, bal = one_split(X, y, g, k)
    speakers = pd.unique(g)
    label = pd.Series(y, index=g).groupby(level=0).first().loc[speakers].to_numpy()
    rng = np.random.default_rng(SEED)
    shuffled = []                       # drawn in order first, so the result never depends on cores
    for _ in range(n_perm):
        new = dict(zip(speakers, rng.permutation(label)))
        shuffled.append(np.array([new[s] for s in g]))
    null = np.array(Parallel(n_jobs=N_JOBS, batch_size=25)(
        delayed(one_split)(X, yp, g, k) for yp in shuffled)).reshape(-1, 2)
    # +1 counts the real labelling itself; the tiny margin absorbs float rounding.
    p = lambda real, v: float((np.sum(v >= real - 1e-12) + 1) / (n_perm + 1))
    return {"split_acc": acc, "split_bal": bal, "p_acc": p(acc, null[:, 0]),
            "p_bal": p(bal, null[:, 1]), "null_bal_mean": float(null[:, 1].mean())}


def model_sets(d: pd.DataFrame, voice_cols) -> dict:
    """The models that can be run on this table. Age and sex only if every row has them."""
    demo = [c for c in ("age", "sex_male") if c in d and d[c].notna().all() and d[c].nunique() > 1]
    name = {"age": "Age", "sex_male": "Sex"}
    dname = " and ".join(name[c].lower() if i else name[c] for i, c in enumerate(demo))
    sets = {"Voice only": voice_cols, "Recording properties only": RECORDING_COLUMNS}
    if demo:
        sets[f"{dname} only"] = demo
    sets["Voice + recording"] = voice_cols + RECORDING_COLUMNS
    if demo:
        sets[f"{dname} + voice"] = demo + voice_cols
        sets["Everything combined"] = demo + voice_cols + RECORDING_COLUMNS
    return sets


def find_age_window(d: pd.DataFrame):
    """Widest-fitting age range (5-year steps) where the two groups' ages look alike.

    "Alike" = medians within 3 years and no significant difference (Mann-Whitney
    p > 0.05), with at least TINY speakers per group. Among those, keep the most
    speakers in the smaller group, then the most speakers overall.
    """
    s = per_speaker(d)
    lo0, hi0 = int(np.floor(s.age.min() / 5) * 5), int(np.ceil(s.age.max() / 5) * 5)
    best = None
    for lo in range(lo0, hi0, 5):
        for hi in range(lo + 10, hi0 + 5, 5):
            w = s[(s.age >= lo) & (s.age <= hi)]
            a, b = w[w.y == 0].age, w[w.y == 1].age
            if min(len(a), len(b)) < TINY or abs(a.median() - b.median()) > MAX_MEDIAN_AGE_GAP:
                continue
            if mannwhitneyu(a, b).pvalue <= 0.05:
                continue
            key = (min(len(a), len(b)), len(w), -(hi - lo))
            if best is None or key > best[0]:
                best = (key, (lo, hi))
    return None if best is None else best[1]


def size_warnings(d: pd.DataFrame, pos: str, neg: str) -> list[str]:
    s = per_speaker(d)
    n1, n0 = int(s.y.sum()), int((s.y == 0).sum())
    small, big = min(n0, n1), max(n0, n1)
    out = []
    margin = 1.96 * np.sqrt(0.25 / len(s)) * 100
    if small < TINY:
        out.append(f"Very small groups: only {small} speakers in the smaller group. Treat every "
                   "number here as a rough hint, not a result.")
    elif small < SMALL:
        out.append(f"Small groups: {small} speakers in the smaller group. A few different "
                   "volunteers could change the answer.")
    if len(s) < 200:
        out.append(f"With {len(s)} speakers, chance alone can move an accuracy by about "
                   f"{margin:.0f} percentage points either way.")
    if big / small > MAX_IMBALANCE:
        out.append(f"Unequal groups ({n0} {neg}, {n1} {pos}). Read balanced accuracy, not "
                   "accuracy: always guessing the larger group already scores "
                   f"{big / len(s):.0%}.")
    if n_splits_for(d) < N_SPLITS:
        out.append(f"Too few speakers for {N_SPLITS} folds, so {n_splits_for(d)} were used.")
    return out


def run_subset(name, d, voice_cols, pos, neg, repeats, n_perm) -> dict:
    s = per_speaker(d)
    res = {"name": name, "n_recordings": len(d), "n_neg": int((s.y == 0).sum()),
           "n_pos": int(s.y.sum()), "warnings": size_warnings(d, pos, neg), "models": []}
    if "age" in d and d.age.notna().all():
        a, b = s[s.y == 0].age, s[s.y == 1].age
        res["age"] = {"median_neg": float(a.median()), "median_pos": float(b.median()),
                      "p": float(mannwhitneyu(a, b).pvalue)}
    folds = {}
    print(f"\n{name}: {res['n_neg']} {neg}, {res['n_pos']} {pos} speakers, {len(d)} recordings")
    for m, cols in model_sets(d, voice_cols).items():
        cv = folds[m] = cross_validate(d, cols, repeats)
        bal = cv["bal"][~np.isnan(cv["bal"])]
        perm = permutation_test(d, cols, n_perm)
        row = {"model": m, "n_features": len(cols), "bal_mean": float(bal.mean()),
               "bal_sd": float(bal.std()), "bal_p5": float(np.percentile(bal, 5)),
               "bal_p95": float(np.percentile(bal, 95)), "acc_mean": float(cv["acc"].mean()),
               "acc_sd": float(cv["acc"].std()), "folds_used": len(bal), **perm}
        res["models"].append(row)
        print(f"  {m:28s} balanced {row['bal_mean']:.3f} (SD {row['bal_sd']:.3f}, 5-95% "
              f"{row['bal_p5']:.2f}-{row['bal_p95']:.2f})  accuracy {row['acc_mean']:.3f}  "
              f"p = {row['p_bal']:.3f} (plain accuracy {row['p_acc']:.3f})", flush=True)

    # Same folds, so repeats can be compared one by one.
    def wins(a, b):
        diff = (folds[a]["bal"] - folds[b]["bal"]).reshape(repeats, -1)
        means = np.nanmean(diff, axis=1)
        return {"model": a, "versus": b, "mean_difference": float(np.nanmean(diff)),
                "repeats_better": int((means > 0).sum()), "repeats": repeats}
    names = list(folds)
    res["comparisons"] = [wins("Voice only", "Recording properties only"),
                          wins("Voice + recording", "Recording properties only")]
    demo = next((n for n in names if n.endswith("only") and n[:3] in ("Age", "Sex")), None)
    if demo:
        res["demo_model"] = demo
        res["comparisons"] += [wins("Voice only", demo), wins(demo.replace("only", "+ voice"), demo)]
    return res


# ---------------------------------------------------------------------------
# Plain-language findings, always worded from the numbers
# ---------------------------------------------------------------------------
def findings(sub: dict) -> list[tuple[str, str]]:
    """(tone, sentence) pairs; tone is 'bad', 'ok' or 'note'."""
    m = {r["model"]: r for r in sub["models"]}
    v, rec = m["Voice only"], m["Recording properties only"]
    out = []
    pv = f"p = {v['p_bal']:.3f}"
    if v["p_bal"] < 0.05 and v["bal_mean"] > 0.5:
        out.append(("ok", f"The voice model beats chance ({v['bal_mean']:.2f}, {pv}). That alone "
                          "doesn't show it is hearing the disease; see the next checks."))
    else:
        out.append(("bad", f"The voice model is not distinguishable from guessing "
                           f"({v['bal_mean']:.2f}, {pv})."))
    if rec["p_bal"] < 0.05 and rec["bal_mean"] > 0.5:
        rel = "as well as or better than" if rec["bal_mean"] >= v["bal_mean"] else "less well than"
        out.append(("bad", f"Recording properties alone predict the label ({rec['bal_mean']:.2f}, "
                           f"p = {rec['p_bal']:.3f}), {rel} the voice. The two groups were probably "
                           "recorded differently, and a model could learn that instead of the voice."))
    else:
        out.append(("ok", f"Recording properties alone do not clearly predict the label "
                          f"({rec['bal_mean']:.2f}, p = {rec['p_bal']:.3f})."))
    if "demo_model" in sub:
        dm = m[sub["demo_model"]]
        what = sub["demo_model"].replace(" only", "")
        if dm["p_bal"] < 0.05 and dm["bal_mean"] > 0.5:
            out.append(("bad", f"{what} alone predict{'' if ' and ' in what else 's'} the label ({dm['bal_mean']:.2f}, "
                               f"p = {dm['p_bal']:.3f}), without hearing anyone. The groups are "
                               "not comparable."))
        else:
            out.append(("ok", f"{what} alone do{'' if ' and ' in what else 'es'} not clearly predict the label "
                              f"({dm['bal_mean']:.2f}, p = {dm['p_bal']:.3f})."))
        c = sub["comparisons"][-1]
        cm = m[c["model"]]
        n = f"in {c['repeats_better']} of {c['repeats']} repeats"
        helped = c["mean_difference"] > 0.02 and c["repeats_better"] >= 0.8 * c["repeats"]
        if helped and cm["p_bal"] < 0.05:
            out.append(("ok", f"Adding the voice to {what.lower()} helped (by "
                              f"{c['mean_difference']:+.2f}, better {n})."))
        elif helped:
            out.append(("note", f"Adding the voice to {what.lower()} scored higher ({n}), but the "
                                f"result ({cm['bal_mean']:.2f}, p = {cm['p_bal']:.3f}) is still not "
                                "distinguishable from guessing."))
        else:
            out.append(("bad", f"Adding the voice to {what.lower()} did not clearly help "
                               f"({c['mean_difference']:+.2f}, better {n})."))
    return out


def verdict(result: dict) -> str:
    """One headline sentence for the whole audit."""
    main = result["subsets"][0]
    m = {r["model"]: r for r in main["models"]}
    v, rec = m["Voice only"], m["Recording properties only"]
    if v["p_bal"] >= 0.05 or v["bal_mean"] <= 0.5:
        return "Not trustworthy: the voice model does no better than guessing on this dataset."
    others = [rec] + ([m[main["demo_model"]]] if "demo_model" in main else [])
    short = lambda o: o["model"].replace(" only", "").lower()
    rivals = [short(o) for o in others if o["p_bal"] < 0.05 and o["bal_mean"] > 0.5]
    if rivals:
        return ("Not shown to be trustworthy: the voice model beats chance, but so "
                + ("does a model" if len(rivals) == 1 else "do models")
                + f" using only {' or '.join(rivals)}.")
    # Not significant on its own, but scoring as high as the voice is still a red flag.
    close = [short(o) for o in others if o["bal_mean"] >= v["bal_mean"] - 0.02]
    if close:
        return (f"Unclear: the voice model beats chance, but {' and '.join(close)} alone scored "
                "about as well, so this dataset can't show that the voice is what matters.")
    if "demo_model" not in main:
        return ("Promising but incomplete: the voice model beats chance and recording properties "
                "alone do not, but without ages a difference in age can't be ruled out.")
    return ("Passed these checks: the voice model beats chance, and recording properties and "
            "age/sex alone do not. It still needs testing on new speakers from another source.")


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
CSS = """
:root{--bg:#fbfbfa;--panel:#fff;--line:#deded9;--text:#1b1b1a;--mute:#63635e;--accent:#00806a;
--gray:#77777f;--warn:#8a5a00;--warnbg:#fdf5e2}
@media (prefers-color-scheme:dark){:root{--bg:#131315;--panel:#1c1c20;--line:#2f2f36;--text:#ececec;
--mute:#a2a2a7;--accent:#00a888;--gray:#8a8a93;--warn:#f5d27a;--warnbg:#2a2414}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 20px 72px}h1{font-size:26px;line-height:1.25;margin:0 0 4px}
h2{font-size:19px;margin:44px 0 6px;padding-top:20px;border-top:1px solid var(--line)}h3{font-size:15px;margin:24px 0 6px}
p{margin:8px 0;max-width:72ch}.mute{color:var(--mute);font-size:13px}
.notice{border:1px solid var(--line);border-radius:8px;padding:8px 14px;color:var(--mute);font-size:13px;margin:16px 0}
.verdict{font-size:18px;line-height:1.45;font-weight:600;margin:24px 0 8px;max-width:60ch}
ul{padding-left:20px;margin:8px 0;max-width:74ch}li{margin:6px 0}
.warn{background:var(--warnbg);color:var(--warn);border-radius:8px;padding:8px 14px;margin:8px 0;font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mute);font-weight:500;font-size:13px}
svg{display:block;width:100%;height:auto;margin:12px 0}svg text{fill:var(--text);font-size:13px}
svg .m{fill:var(--mute);font-size:12px}
"""


def svg_chart(sub: dict) -> str:
    """Dot = mean balanced accuracy, line = 5th-95th percentile of folds, dashed = chance."""
    left, right, w, row = 220, 60, 860, 36
    h = row * len(sub["models"]) + 46
    x = lambda v: left + v * (w - left - right)
    p = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Balanced accuracy of each model with '
         'spread across folds; the same numbers are in the table below">']
    for t in (0, .25, .5, .75, 1):
        dash = ' stroke-dasharray="4 4"' if t == .5 else ""
        p.append(f'<line x1="{x(t):.0f}" x2="{x(t):.0f}" y1="6" y2="{h - 38}" '
                 f'stroke="var(--{"mute" if t == .5 else "line"})"{dash}/>'
                 f'<text class="m" x="{x(t):.0f}" y="{h - 20}" text-anchor="middle">'
                 f'{"0.50 chance" if t == .5 else f"{t:.2f}"}</text>')
    for i, r in enumerate(sub["models"]):
        y = 24 + i * row
        c = "var(--accent)" if r["model"] == "Voice only" else "var(--gray)"
        tip = (f'{r["model"]}: {r["bal_mean"]:.2f}, folds {r["bal_p5"]:.2f} to {r["bal_p95"]:.2f}, '
               f'p = {r["p_bal"]:.3f}')
        p.append(f'<g><title>{html.escape(tip)}</title>'
                 f'<rect x="0" y="{y - row / 2:.0f}" width="{w}" height="{row}" fill="transparent"/>'
                 f'<text x="0" y="{y + 4}">{html.escape(r["model"])}</text>'
                 f'<line x1="{x(r["bal_p5"]):.1f}" x2="{x(r["bal_p95"]):.1f}" y1="{y}" y2="{y}" '
                 f'stroke="{c}" stroke-width="2" stroke-linecap="round" opacity=".6"/>'
                 f'<circle cx="{x(r["bal_mean"]):.1f}" cy="{y}" r="6" fill="{c}" stroke="var(--bg)" '
                 f'stroke-width="2"/><text x="{w}" y="{y + 4}" text-anchor="end">'
                 f'{r["bal_mean"]:.2f}</text></g>')
    p.append(f'<text class="m" x="{x(.5):.0f}" y="{h - 3}" text-anchor="middle">Balanced accuracy on '
             'speakers the model never saw (dot = mean, line = 5th-95th percentile of folds)</text></svg>')
    return "".join(p)


def write_report(res: dict, path: Path):
    e = html.escape
    pos, neg = e(res["positive"]), e(res["negative"])
    b = [f"<h1>Voice dataset audit: {e(res['title'])}</h1>",
         f"<div class='mute'>{res['date']} · {e(res['feature_description'])}</div>",
         f"<div class='notice'>{PROTOTYPE_LABEL}. This report judges a dataset and a method, not a person.</div>",
         f"<div class='verdict'>{e(res['verdict'])}</div>"]
    for n in res["notes"]:
        b.append(f"<div class='warn'>{e(n)}</div>")
    for sub in res["subsets"]:
        b.append(f"<h2>{e(sub['name'])}</h2><p class='mute'>{sub['n_neg']} {neg} and {sub['n_pos']} {pos} "
                 f"speakers, {sub['n_recordings']} recordings."
                 + (f" Median age {sub['age']['median_neg']:.0f} vs {sub['age']['median_pos']:.0f} "
                    f"(difference p = {sub['age']['p']:.2g})." if "age" in sub else "") + "</p>")
        b += [f"<div class='warn'>{e(w)}</div>" for w in sub["warnings"]]
        b.append("<ul>" + "".join(f"<li>{e(t)}</li>" for _, t in findings(sub)) + "</ul>")
        b.append(svg_chart(sub))
        b.append("<div class='scroll'><table><tr><th>Model</th><th>Features</th><th>Balanced accuracy</th>"
                 "<th>SD across folds</th><th>5th-95th pct</th><th>Accuracy</th><th>Permutation p</th></tr>"
                 + "".join(f"<tr><td>{e(r['model'])}</td><td>{r['n_features']}</td><td>{r['bal_mean']:.3f}</td>"
                           f"<td>{r['bal_sd']:.3f}</td><td>{r['bal_p5']:.2f}-{r['bal_p95']:.2f}</td>"
                           f"<td>{r['acc_mean']:.3f}</td><td>{r['p_bal']:.3f}</td></tr>" for r in sub["models"])
                 + "</table></div>")
    b.append(f"""<h2>How to read this</h2><ul>
<li><b>Balanced accuracy</b> averages the share of each group labelled correctly, so 0.50 is guessing even when one group is larger.</li>
<li><b>Recording properties</b> are clip length, loudness, noise floor, and silence at the start and end. They say nothing about health, so if they predict the label, something other than the voice separates the groups.{' In reading or conversation, clip length also depends on how fast someone speaks, so it is not purely a recording property.' if res['feature_kind'] == 'speech' else ''}</li>
<li><b>Permutation p</b> is the share of {res['n_permutations']} models trained on shuffled labels that did as well as the real one, on one fixed split. Below 0.05 is unlikely to be luck. The p-values are not corrected for testing several models.</li>
<li><b>Spread across folds</b> shows how much the answer depends on who was tested. Folds overlap between repeats, so it is not a confidence interval.</li></ul>
<h2>Method</h2><p>Logistic regression with settings fixed in advance (standardised features, C = 1, balanced class weights). Stratified cross-validation grouped by speaker, {N_SPLITS} folds, {res['n_repeats']} repeats: no speaker is ever in both training and test data. Scaling is fitted on training speakers only. Labels are shuffled between speakers in the permutation test.</p>
<p>The age-matched subset, if shown, is the range in 5-year steps where the groups' median ages are within {MAX_MEDIAN_AGE_GAP:.0f} years and do not differ significantly, keeping as many speakers as possible (or a range set by the user). "Not significantly different" is weak evidence of a true match when groups are small.</p>""")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
                    f"content='width=device-width,initial-scale=1'><title>Audit: {e(res['title'])}</title>"
                    f"<style>{CSS}</style></head><body><main>{''.join(b)}</main></body></html>")


# ---------------------------------------------------------------------------
def audit(audio, csv, out, positive=None, kind="vowel", n_perm=1000, repeats=N_REPEATS,
          age_window=None, title=None) -> dict:
    audio, csv, out = Path(audio), Path(csv), Path(out)
    t, pos, neg = load_table(audio, csv, positive)
    print(f"{len(t)} recordings, {t.speaker_id.nunique()} speakers; patient group = {pos}")
    d, bad = measure(t, kind)
    voice_cols = FEATURE_KINDS[kind][1]
    notes = []
    if bad:
        notes.append(f"{len(bad)} recording(s) could not be measured and were left out of every model.")
        print("Left out:", ", ".join(bad))
    if len(d) == 0 or per_speaker(d).y.value_counts().reindex([0, 1], fill_value=0).min() < MIN_GROUP:
        raise AuditError(f"Each group needs at least {MIN_GROUP} speakers with usable recordings.")

    has_age = "age" in d and d.age.notna().any()
    has_sex = "sex_male" in d and d.sex_male.notna().any()
    if not has_age:
        notes.append("No ages were supplied, so the age comparison and the age-matched subset were "
                     "skipped. A difference in age between the groups can't be ruled out as the "
                     "explanation for any result here.")
        d = d.drop(columns=[c for c in ("age",) if c in d])
    if not has_sex:
        notes.append("Sex was not supplied, so it could not be checked.")
        d = d.drop(columns=[c for c in ("sex_male",) if c in d])
    if (d.groupby("speaker_id").size() > 1).any():
        notes.append("Some speakers have several recordings. They always stay in the same fold.")

    args = (voice_cols, pos, neg, repeats, n_perm)
    subsets = [run_subset("All speakers", d, *args)]
    known = [c for c in ("age", "sex_male") if c in d]
    full = d.dropna(subset=known).reset_index(drop=True) if known else d
    if len(full) < len(d):
        notes.append(f"Age or sex is missing for {len(d) - len(full)} recording(s). Comparisons that "
                     "need them use only the recordings that have them.")
        if per_speaker(full).y.value_counts().reindex([0, 1], fill_value=0).min() >= MIN_GROUP:
            subsets.append(run_subset("Speakers with known age and sex", full, *args))
        else:
            has_age = False
    if has_age:
        win = tuple(age_window) if age_window else find_age_window(full)
        w = full[(full.age >= win[0]) & (full.age <= win[1])].reset_index(drop=True) if win else full[:0]
        ok = len(w) and per_speaker(w).y.value_counts().reindex([0, 1], fill_value=0).min() >= MIN_GROUP
        if ok:
            subsets.append(run_subset(f"Age-matched, {win[0]:g}-{win[1]:g} years", w, *args))
        else:
            notes.append("No age range keeps enough speakers of similar age in both groups, so there "
                         "is no age-matched subset. That is itself a warning about this dataset.")
    res = {"title": title or csv.stem, "date": date.today().isoformat(), "positive": pos,
           "negative": neg, "feature_kind": kind,
           "feature_description": f"{len(voice_cols)} voice features from "
                                  + ("a held vowel" if kind == "vowel" else "running speech"),
           "n_permutations": n_perm, "n_repeats": repeats, "n_unmeasured": len(bad),
           "notes": notes, "subsets": subsets}
    res["verdict"] = verdict(res)
    for s in subsets:
        s["findings"] = [x for _, x in findings(s)]
    write_report(res, out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    print(f"\n{res['verdict']}\nReport: {out}\nNumbers: {out.with_suffix('.json')}")
    return res


def main():
    ap = argparse.ArgumentParser(description="Audit a voice dataset. Research prototype, not a diagnosis.")
    ap.add_argument("--audio", required=True, help="folder of WAV files")
    ap.add_argument("--csv", required=True, help="filename, speaker_id, label, optional age and sex")
    ap.add_argument("--out", default="audit_report.html")
    ap.add_argument("--positive", help="label of the patient group")
    ap.add_argument("--features", choices=list(FEATURE_KINDS), default="vowel")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--age-window", type=float, nargs=2, metavar=("MIN", "MAX"))
    ap.add_argument("--title", help="name shown on the report")
    a = ap.parse_args()
    if a.permutations < 1 or a.repeats < 1:
        sys.exit("Error: --permutations and --repeats must be at least 1.")
    try:
        audit(a.audio, a.csv, a.out, a.positive, a.features, a.permutations, a.repeats,
              a.age_window, a.title)
    except AuditError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
