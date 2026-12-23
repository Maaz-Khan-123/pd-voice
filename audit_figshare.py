"""
Run audit.py on the figshare dataset and check it reproduces steps 2 and 4.

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Writes data/figshare/speakers.csv (holds ages, so it stays in the git-ignored data
folder), results/audit_figshare.html and .json, then compares every number the audit
shares with the saved step 2 / step 4 results. Exits with an error on any mismatch.
Run: .venv/bin/python audit_figshare.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

from audit import audit
from step1_extract_features import load_metadata, DATA


def main():
    meta = load_metadata()
    csv = DATA / "speakers.csv"
    pd.DataFrame({"filename": [str(p.relative_to(DATA)) for p in meta.path],
                  "speaker_id": meta.sample_id, "label": meta.label.map({0: "HC", 1: "PD"}),
                  "age": meta.age, "sex": meta.sex}).to_csv(csv, index=False)
    # Step 4 used ages 55-80, so use the same range here. (Left to search by itself, the
    # audit picks 55-90: the same 11 healthy speakers plus three more Parkinson's speakers.)
    res = audit(DATA, csv, "results/audit_figshare.html", title="figshare held vowels",
                age_window=(55, 80))

    s2 = pd.read_csv("results/step2_cv_results.csv")
    s4 = pd.read_csv("results/step4_covariates.csv")
    allsp = {m["model"]: m for m in res["subsets"][0]["models"]}
    matched = next(s for s in res["subsets"] if s["name"].startswith("Age-matched"))
    match = {m["model"]: m for m in matched["models"]}
    old2 = s2[(s2.subset == "All participants") & (s2.model == "logreg")].set_index("features")
    def old4(subset, model):
        return s4[(s4.subset == subset) & (s4.classifier == "logreg") & (s4.model == model)].iloc[0]
    log = Path("results/step2_log.txt").read_text()
    def old_p(name):
        return float(re.search(re.escape(name) + r"\s+logreg accuracy .*? p = ([\d.]+)", log).group(1))

    checks = [("accuracy, voice (step 2)", allsp["Voice only"]["acc_mean"], old2.loc["Voice (18 features)"].acc_mean),
              ("accuracy, recording only (step 2)", allsp["Recording properties only"]["acc_mean"],
               old2.loc["Recording only (sanity check)"].acc_mean),
              ("accuracy, age + sex (step 2)", allsp["Age and sex only"]["acc_mean"], old2.loc["Age + sex"].acc_mean),
              ("permutation p, voice (step 2)", round(allsp["Voice only"]["p_acc"], 3), old_p("Voice (18 features)")),
              ("permutation p, recording only (step 2)", round(allsp["Recording properties only"]["p_acc"], 3),
               old_p("Recording only (sanity check)"))]
    for label, new, old in (("Age and sex only", "Age and sex only", "A: age + sex"),
                            ("Voice only", "Voice only", "B: voice only"),
                            ("Age, sex, voice", "Age and sex + voice", "C: age + sex + voice")):
        checks.append((f"balanced, all speakers, {label} (step 4)", allsp[new]["bal_mean"],
                       old4("All speakers", old).bal_acc_mean))
        checks.append((f"balanced, age-matched, {label} (step 4)", match[new]["bal_mean"],
                       old4("Age-matched 55-80", old).bal_acc_mean))
    print(f"\n{matched['name']}\n")
    bad = 0
    for name, new, old in checks:
        same = abs(new - old) < 1e-6
        bad += not same
        print(f"  {'same     ' if same else 'DIFFERENT'} {name:52s} audit {new:.4f}  saved {old:.4f}")
    sys.exit(f"{bad} number(s) differ from the saved results." if bad else 0)


if __name__ == "__main__":
    main()
