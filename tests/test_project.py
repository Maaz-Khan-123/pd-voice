"""
Tests for the audit tool, quality check, repeat study and app. No dataset needed.

Run: .venv/bin/python -m unittest discover tests
All audio here is computer-generated (make_sample.vowel).
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audit import AuditError, audit, load_table, find_age_window          # noqa: E402
from audio_tools import add_noise                                          # noqa: E402
from make_sample import SR, vowel                                          # noqa: E402
from quality import check_quality                                          # noqa: E402
from scoring import group_averages, spread                                 # noqa: E402

GOOD = vowel(1, 150.0)


def codes(x, sr=SR):
    return {c for c, _, _ in check_quality(parselmouth.Sound(x, sampling_frequency=sr)).problems}


class Quality(unittest.TestCase):
    def test_good_clip_passes(self):
        self.assertEqual(codes(GOOD), set())

    def test_short(self):
        self.assertEqual(codes(vowel(1, 150.0, seconds=1.2)), {"too_short"})

    def test_clipped_even_if_turned_down_later(self):
        self.assertIn("clipped", codes(np.clip(GOOD * 4, -0.6, 0.6) * 0.5))

    def test_noisy(self):
        noisy = add_noise(parselmouth.Sound(GOOD, sampling_frequency=SR), 8)
        self.assertIn("noisy", codes(noisy.values[0]))

    def test_uneven(self):
        ramp = 10 ** (np.linspace(0, -25, len(GOOD)) / 20)
        self.assertIn("uneven", codes(GOOD * ramp))

    def test_octave_jump(self):
        two = np.concatenate([vowel(1, 120.0, 2.0, 0.0), vowel(2, 245.0, 2.0, 0.0)])
        self.assertIn("octave", codes(two))

    def test_silence_and_noise_only(self):
        self.assertEqual(codes(np.zeros(3 * SR)), {"no_voice"})
        self.assertTrue(codes(np.random.default_rng(0).normal(0, 0.1, 3 * SR)))


class Averages(unittest.TestCase):
    def test_groups_do_not_reuse_clips(self):
        self.assertEqual(group_averages([1, 2, 3, 4, 5, 6, 100]), [2, 5])

    def test_spread(self):
        s = spread([0.2, 0.4, 0.6])
        self.assertAlmostEqual(s["mean"], 0.4)
        self.assertAlmostEqual(s["sd"], 0.2)
        self.assertAlmostEqual(s["range"], 0.4)
        self.assertIsNone(spread([0.5])["sd"])


class Audit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def table(self, **extra):
        """8 speakers per group, two clips each. Group PD is recorded with more edge silence."""
        rows = []
        for i in range(16):
            for take in range(2):
                name = f"s{i}_{take}.wav"
                pd_ = i % 2
                sf.write(self.dir / name, vowel(i * 10 + take, 120 + 5 * i, 1.5, 0.1 + 0.4 * pd_), SR)
                rows.append({"filename": name, "speaker_id": f"s{i}", "label": "PD" if pd_ else "HC"})
        t = pd.DataFrame(rows).assign(**extra)
        t.to_csv(self.dir / "t.csv", index=False)
        return self.dir / "t.csv"

    def test_finds_a_planted_recording_difference(self):
        csv = self.table()
        r = audit(self.dir, csv, self.dir / "r.html", n_perm=60, repeats=3)
        m = {x["model"]: x for x in r["subsets"][0]["models"]}
        self.assertGreater(m["Recording properties only"]["bal_mean"], 0.95)
        self.assertLess(m["Recording properties only"]["p_bal"], 0.05)
        self.assertNotIn("Passed", r["verdict"])
        self.assertTrue(any("Very small groups" in w for w in r["subsets"][0]["warnings"]))
        self.assertTrue(any("No ages" in n for n in r["notes"]))
        page = (self.dir / "r.html").read_text()
        self.assertIn("not a diagnosis", page)
        self.assertNotIn("s3_0.wav", page)
        json.loads((self.dir / "r.json").read_text())

    def test_bad_inputs_are_explained(self):
        csv = self.table()
        t = pd.read_csv(csv)
        cases = {"needs these columns": t.drop(columns="speaker_id"),
                 "more than once": pd.concat([t, t.iloc[:1]]),
                 "exactly two": t.assign(label="HC"),
                 "not found": t.assign(filename=t.filename + "x"),
                 "both labels": t.assign(speaker_id="same"),
                 "patient group": t.assign(label=t.label.map({"HC": "a", "PD": "b"}))}
        for text, bad in cases.items():
            bad.to_csv(self.dir / "bad.csv", index=False)
            with self.subTest(text), self.assertRaisesRegex(AuditError, text):
                load_table(self.dir, self.dir / "bad.csv", None)

    def test_age_window(self):
        young, old = np.arange(20, 60, 2.0), np.arange(60, 80, 1.0)
        d = pd.DataFrame({"speaker_id": range(60), "age": np.r_[young, old[:10], old, old[10:]],
                          "y": [0] * 30 + [1] * 30})
        lo, hi = find_age_window(d)
        self.assertGreaterEqual(lo, 50)
        self.assertIsNone(find_age_window(d.assign(age=np.r_[np.full(30, 30.0), np.full(30, 70.0)])))


class Retest(unittest.TestCase):
    def test_scores_clips_and_leaves_bad_ones_out(self):
        with tempfile.TemporaryDirectory() as t:
            same = Path(t) / "retest_same"
            same.mkdir()
            for i in range(6):
                sf.write(same / f"{i:02d}.wav", vowel(i, 145.0 + i), SR)
            sf.write(same / "99_short.wav", vowel(9, 150.0, 1.0), SR)
            out = Path(t) / "out.json"
            p = subprocess.run([sys.executable, "step5_retest.py", "--root", t, "--out", str(out)],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            r = json.loads(out.read_text())["same"]
            self.assertEqual((r["n_used"], r["n_rejected"]), (6, 1))
            self.assertEqual(r["models"]["full"]["three_clip"]["n"], 2)
            self.assertAlmostEqual(np.mean(r["models"]["full"]["scores"]),
                                   r["models"]["full"]["three_clip"]["mean"], places=3)

    def test_no_clips_writes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out.json"
            p = subprocess.run([sys.executable, "step5_retest.py", "--root", t, "--out", str(out)],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertFalse(out.exists())


class App(unittest.TestCase):
    def run_app(self, three=False, model=None):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        if three:
            at.session_state["mode"] = "Three clips and average"
        if model:
            at.session_state["model"] = model
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        return at, " ".join(m.value for m in at.markdown)

    def test_first_visit(self):
        at, text = self.run_app()
        self.assertEqual([t.label for t in at.tabs],
                         ["Record", "Your voice vs. dataset", "Noise test", "Reliability", "Evaluation"])
        self.assertIn("Research prototype, not a diagnosis", text)
        self.assertIn("Computer-generated", text)

    def test_three_clips(self):
        _, text = self.run_app(three=True)
        self.assertIn("Average of three", text)
        self.assertNotIn("Not yet", text)

    def test_random_forest(self):
        self.run_app(three=True, model="rf")

    def test_rejected_clip_shows_no_score(self):
        import app
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "short.wav"
            sf.write(p, vowel(1, 150.0, 1.2), SR)
            r = app.analyse_clip.__wrapped__ if hasattr(app.analyse_clip, "__wrapped__") else app.analyse_clip
            c = r(p.read_bytes(), "short.wav", "logreg", True)
        self.assertFalse(c["ok"])
        self.assertIsNone(c["score"])
        self.assertIsNone(c["score_small"])


if __name__ == "__main__":
    unittest.main()
