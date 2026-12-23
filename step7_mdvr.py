"""
Step 7: audit the MDVR-KCL dataset (running speech, King's College London, 2017).

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

MDVR-KCL holds phone recordings of people reading aloud and talking, not held vowels.
So it gets its own features (speech_features.py) and its own models, trained and tested
inside this dataset. The vowel model is never applied to it. Reading and conversation
are audited separately; each has at most one recording per speaker, so every split is
a split by speaker.

The dataset comes with no ages or sexes, so those comparisons are skipped.

Get the data (CC BY 4.0, about 600 MB): https://zenodo.org/records/2867216
Unzip it into data/mdvr_kcl/ (git-ignored).
Run:     .venv/bin/python step7_mdvr.py            both tasks
         .venv/bin/python step7_mdvr.py ReadText   one task
Outputs: results/audit_mdvr_readtext.html/.json, results/audit_mdvr_spontaneousdialogue.html/.json
"""

import re
import sys
from pathlib import Path

import pandas as pd

from audit import audit

DATA = Path("data/mdvr_kcl")
TASKS = {"ReadText": "MDVR-KCL, reading aloud",
         "SpontaneousDialogue": "MDVR-KCL, conversation"}


def speaker_table(task: str) -> pd.DataFrame:
    """Speaker and label from names like ID02_pd_2_0_0.wav (one file is spelled ID22hc_...)."""
    rows = []
    for p in sorted(DATA.rglob(f"{task}/*/*.wav")):
        m = re.match(r"(ID\d+)_?(hc|pd)_", p.name, re.IGNORECASE)
        if p.name.startswith("._"):
            continue
        if not m or m[2].upper() != p.parent.name:
            raise SystemExit(f"Can't read speaker and label from {p}")
        rows.append({"filename": str(p.relative_to(DATA)), "speaker_id": m[1], "label": m[2].upper()})
    if not rows:
        raise SystemExit(f"No {task} recordings in {DATA}. Download them from "
                         "https://zenodo.org/records/2867216 and unzip them there.")
    return pd.DataFrame(rows)


def main():
    for task in sys.argv[1:] or TASKS:
        csv = DATA / f"{task.lower()}.csv"
        speaker_table(task).to_csv(csv, index=False)
        audit(DATA, csv, f"results/audit_mdvr_{task.lower()}.html", kind="speech", title=TASKS[task])


if __name__ == "__main__":
    main()
