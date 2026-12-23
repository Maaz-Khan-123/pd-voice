# Can a voice-based Parkinson's score be trusted? A research prototype

> **RESEARCH PROTOTYPE, NOT A DIAGNOSIS.** This is a high-school research project.
> It has not been clinically validated, cannot tell anyone whether they have Parkinson's
> disease, and must not be used to make any health decision.

## In one paragraph

We extracted 18 acoustic features (pitch, jitter, shimmer, harmonics-to-noise ratio and
13 MFCC means) from 81 telephone recordings of a sustained "ahhh" (41 healthy controls,
40 people with Parkinson's), trained two simple classifiers, and evaluated them with
speaker-grouped cross-validation. **The voice model reached about 60% accuracy (chance ≈ 51%),
which a permutation test shows is not significantly better than chance (p ≈ 0.2).**
Three sanity checks point the same way:
**a model that ignores the voice and uses only recording properties (duration, loudness,
noise floor, silence) did better (≈ 69%, p = 0.002)**, **age alone did much better (≈ 82%)**, and
**mild noise or compression moved the scores of both groups together**, until at heavy
degradation the model called nearly everyone "Parkinson's" (noise) or "healthy"
(8 kbps MP3, 4 kHz). The honest conclusion is that **this dataset is too small and too
confounded to show that these features detect Parkinson's**. The project is better read
as a demonstration of *how to check* a voice-biomarker claim than as a detector.

**Live app:** https://pd-voice-maazkhan.streamlit.app ·
**Three-minute demo script:** [DEMO_SCRIPT.md](DEMO_SCRIPT.md)

## Audit your own recordings

`audit.py` checks any set of voice recordings with two groups. It asks one question: does the
voice predict the label any better than things that have nothing to do with the voice?

**1. Install** (once; needs Python 3.13 and, for the app and steps 3 and 5, ffmpeg):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**2. Make a CSV** with one row per recording:

| filename | speaker_id | label | age | sex |
|---|---|---|---|---|
| anna_1.wav | anna | HC | 64 | F |
| anna_2.wav | anna | HC | 64 | F |
| ben_1.wav | ben | PD | 66 | M |

* `filename` is the path inside your audio folder. Files must be WAV.
* `speaker_id` must be the same for every recording of one person. This matters most: if one
  person's clips land in both training and test data, the results look better than they are.
* `label` needs exactly two values. `age` and `sex` are optional, but without ages the audit
  can't tell a disease difference from an age difference, and the report says so.

**3. Run it:**

```bash
.venv/bin/python audit.py --audio my_wavs --csv my_speakers.csv --out report.html
```

Add `--features speech` for reading or conversation (the default is a held "ahhh"),
`--positive PD` if it can't tell which label is the patient group, and `--permutations 200`
for a quick look. Expect about a minute for 80 short clips.

**4. Read the report.** It compares voice only, recording properties only (length, loudness,
noise floor, edge silence), age and sex only, and combined models. Each gets balanced accuracy,
the spread across folds and a permutation p-value, then again on an age-matched subset if ages
exist. It warns when groups are too small or unequal.

| If you see | It means |
|---|---|
| Voice near 0.50, p above 0.05 | The voice model is no better than guessing |
| Recording properties do as well as the voice | The groups were probably recorded differently |
| Age and sex do as well as the voice | The groups differ in age or sex, not just in health |
| Voice beats chance, the others don't | Worth testing on new speakers from another source |

The report and its `.json` hold totals only: no filenames, speaker IDs or individual ages. Keep
your CSV private.

---

## 1. Data

Source: figshare dataset of sustained /a/ recordings made by participants on their own
telephones (see [Citations](#citations)). Files: `data/figshare/HC_AH/HC_AH/*.wav`,
`data/figshare/PD_AH/PD_AH/*.wav`, `data/figshare/Demographics_age_sex.xlsx`
(sheet `Parselmouth`: `Sample ID`, `Label`, `Age`, `Sex`).

What the data inspection (step 0) found:

| | Healthy controls | Parkinson's |
|---|---|---|
| Recordings | 41 | 40 |
| Age, mean ± SD (range) | 47.7 ± 14.3 (18-79) | 67.0 ± 9.0 (43-85) |
| Under 40 / over 60 | 12 / 7 | 0 / 31 |
| Female / male | 25 / 16 | 19 / 21 |
| Duration, median (range) | 2.9 s (1.6-5.8) | 3.3 s (1.5-7.2) |

* `Sample ID` = WAV file name without `.wav`; every file has exactly one row and vice versa.
* One recording per ID, no duplicate files. There is no separate speaker column, so
  repeat speakers under different IDs can't be ruled out completely (a similarity check
  found no obvious duplicates).
* **All audio is 8 kHz mono** (telephone bandwidth, 0-4 kHz) and **every file is
  peak-normalised to exactly 1.0**. Leading silence was already trimmed from every file.
* **Age is strongly confounded** with diagnosis (p ≈ 2 × 10⁻⁸, Mann-Whitney).
* **Signs that the two groups were collected differently:** the two groups use
  different Sample ID formats (`AH_<3 digits><letter>_<UUID>` vs `AH_<9 digits>-<UUID>`), and ages are
  whole numbers for controls but decimals for Parkinson's. Any difference between
  the groups in how they were recorded could be learned instead of the disease.

## 2. Methods

All code is in this folder; every script is commented.

| File | Purpose |
|---|---|
| `audit.py` | **The reusable audit** for any dataset (see above). |
| `audit_figshare.py` | Runs the audit on figshare and checks it reproduces steps 2 and 4. |
| `features.py` | **The feature-extraction function for held vowels**, used for training, degraded audio and live recordings. Also the recording-only sanity features. |
| `speech_features.py` | Separate features for running speech. |
| `quality.py` | The recording quality check. |
| `scoring.py` | Turns measurements into a score range. |
| `audio_tools.py` | ffmpeg conversion and the degradations (noise, MP3, 4 kHz). |
| `common.py` | Model definitions, grouped CV splitter, chart style. |
| `step1_extract_features.py` | Builds `results/features.csv`. |
| `step2_train_evaluate.py` | Cross-validation, sanity checks, permutation test, final models. |
| `step3_robustness.py` | Degradation test. |
| `step4_covariates.py` | Covariate analysis: age + sex vs voice vs both, all speakers and age-matched. |
| `step5_retest.py` | Repeat-recording study. |
| `step6_small_model.py` | 5-feature vs 18-feature model. |
| `step7_mdvr.py` | Audit of MDVR-KCL. |
| `build_model_c.py`, `make_sample.py` | The app's age-demo model and computer-generated samples. |
| `app.py` | Streamlit app. |
| `tests/` | `.venv/bin/python -m unittest discover tests` (no dataset needed). |

### 2.1 Feature extraction (`features.py`)
For every recording: mix to mono → resample to 8 kHz (so a 48 kHz laptop recording
matches the telephone training data) → peak-normalise → trim to the span between the
first and last voiced frame → measure with Praat via Parselmouth:

* **Pitch (F0)** mean and SD over voiced frames (autocorrelation, 75-500 Hz).
* **Jitter (local)** and **shimmer (local)** from a cross-correlation PointProcess,
  Praat default parameters (period 0.1-20 ms, max period factor 1.3, max amplitude factor 1.6).
* **HNR** (cross-correlation harmonicity, mean over defined frames).
* **13 MFCC means** (c0-c12; Praat MFCC, 15 ms windows, 5 ms steps, mel filters up to 4 kHz).

**Recording-only sanity features** (computed on the raw file, never given to the voice
model): clip duration, overall RMS loudness (dBFS), noise floor (5th percentile of 25 ms
frame energy), leading and trailing silence (frames > 30 dB below the loudest frame).

### 2.2 Models and evaluation (`step2_train_evaluate.py`)
* **Logistic regression** (standardised features, C = 1, balanced class weights) and
  **random forest** (300 trees, min. 2 samples per leaf, balanced). Settings were fixed
  in advance; nothing was tuned on this data.
* **Stratified grouped 5-fold cross-validation, grouped by speaker**, repeated 20 times
  with different shuffles = **100 test folds**. A speaker is never in both training and
  test data. Feature scaling is fitted inside each training fold.
* Metrics: accuracy, **sensitivity** (Parkinson's correctly flagged), **specificity**
  (controls correctly cleared), AUC, with the spread across folds.
* Sanity checks with the identical procedure: recording-only features, age only, sex
  only, age + sex. The whole analysis was repeated on the **ages 40-80** subset.
* **Permutation test:** retrain on speaker-level shuffled labels (1000 shuffles for
  logistic regression, 100 for random forest) to see how often chance matches the real score.

### 2.3 Robustness test (`step3_robustness.py`)
Models are trained on clean features from the training speakers. The **held-out**
speakers' audio is degraded and passed through the same `extract_features()`:
white noise at 30, 20, 10, 5, 0 dB SNR; MP3 (ffmpeg/LAME) at 32, 16, 8 kbps; and
resampling to 4 kHz (removes everything above 2 kHz). The original plan's "8 kHz
resample" was dropped because the data are already 8 kHz. 5 × 5-fold grouped CV.

## 3. Results

### 3.1 Cross-validated accuracy (100 test folds; mean, SD across folds)

![Step 2 accuracy](results/step2_accuracy.png)

**All participants (41 HC, 40 PD).** Chance = 50.6%.

| Features | Model | Accuracy (SD) | 5th-95th pct of folds | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|---|
| Voice (18) | Logistic regression | 0.606 (0.103) | 0.44-0.76 | 0.594 | 0.617 | 0.630 |
| Voice (18) | Random forest | 0.578 (0.120) | 0.38-0.75 | 0.595 | 0.562 | 0.605 |
| **Recording only (sanity)** | Logistic regression | **0.692** (0.094) | 0.50-0.88 | 0.593 | 0.789 | 0.757 |
| Recording only (sanity) | Random forest | 0.657 (0.103) | 0.50-0.81 | 0.559 | 0.752 | 0.691 |
| **Age only** | Logistic regression | **0.824** (0.086) | 0.69-0.94 | 0.821 | 0.827 | 0.854 |
| Age only | Random forest | 0.787 (0.080) | 0.69-0.94 | 0.834 | 0.741 | 0.828 |
| Sex only | Logistic regression | 0.565 (0.111) | 0.41-0.75 | 0.525 | 0.604 | 0.509 |
| Age + sex | Logistic regression | 0.817 (0.089) | 0.68-0.94 | 0.815 | 0.819 | 0.844 |

**Ages 40-80 only (32 HC, 37 PD; median age 51 vs 68, so still confounded).**

| Features | Model | Accuracy (SD) | AUC |
|---|---|---|---|
| Voice (18) | Logistic regression | 0.597 (0.133) | 0.638 |
| Voice (18) | Random forest | 0.615 (0.117) | 0.658 |
| Recording only (sanity) | Logistic regression | 0.650 (0.128) | 0.739 |
| Age only | Logistic regression | 0.777 (0.089) | 0.801 |

Full table: `results/step2_cv_results.csv`.

**Permutation test** (one fixed 5-fold split; p = fraction of shuffled-label runs that
matched or beat the real accuracy):

| Features | Model | Real accuracy | Mean accuracy with shuffled labels | p | Shuffles |
|---|---|---|---|---|---|
| Voice (18) | Logistic regression | 0.568 | 0.501 | **0.19** | 1000 |
| Voice (18) | Random forest | 0.568 | 0.506 | **0.23** | 100 |
| Recording only (sanity) | Logistic regression | 0.716 | 0.502 | **0.002** | 1000 |
| Recording only (sanity) | Random forest | 0.630 | 0.511 | 0.07 | 100 |

**The voice models are not statistically distinguishable from chance** (about 1 in 5
label-shuffled runs did as well). **The recording-only model is** (p = 0.002). In this
dataset, how a clip was recorded is a stronger signal than the voice features.

**What the voice model relies on** (held-out permutation importance,
`results/step2_feature_importance.csv`): mean pitch dominates the logistic regression,
followed by MFCC c0 (overall energy) and a few high MFCCs. Jitter, shimmer and HNR, the
classic dysphonia measures, contributed almost nothing, and none of them differed
between groups (all p > 0.7). Mean pitch was *higher* in the Parkinson's group even
though it has more men (PD men median 158 Hz vs control men 115 Hz). That could be
a real effect, a pitch-tracking error, or a recording difference; this dataset can't tell
which.

### 3.2 Robustness to degraded audio

![Step 3 robustness](results/step3_robustness.png)

Logistic regression (full table incl. random forest: `results/step3_robustness.csv`):

| Condition | Accuracy | Sensitivity | Specificity | Mean score HC | Mean score PD | % of recordings whose label flipped |
|---|---|---|---|---|---|---|
| Clean | 0.603 | 0.600 | 0.605 | 0.46 | 0.56 | 0 |
| Noise 30 dB | 0.588 | 0.665 | 0.512 | 0.51 | 0.62 | 8 |
| Noise 20 dB | 0.566 | 0.870 | 0.269 | 0.65 | 0.76 | 30 |
| Noise 10 dB | 0.506 | 0.965 | 0.058 | 0.82 | 0.89 | 46 |
| Noise 5 dB | 0.499 | 0.980 | 0.030 | 0.86 | 0.90 | 49 |
| Noise 0 dB | 0.464 | 0.875 | 0.064 | 0.82 | 0.82 | 51 |
| MP3 32 kbps | 0.600 | 0.595 | 0.605 | 0.46 | 0.56 | 1 |
| MP3 16 kbps | 0.581 | 0.620 | 0.542 | 0.49 | 0.56 | 5 |
| MP3 8 kbps | 0.496 | 0.045 | 0.935 | 0.09 | 0.08 | 45 |
| 4 kHz resample | 0.533 | 0.245 | 0.810 | 0.19 | 0.23 | 42 |

* **Noise makes everyone look "Parkinson's".** Added noise lowers HNR and raises jitter
  and shimmer, which look like the hoarse voice the model associates with Parkinson's.
  At 10 dB SNR (a noisy room) 94% of *healthy* speakers were flagged.
* **Heavy compression and narrow bandwidth make everyone look "healthy",** because they
  shift the MFCCs (by 2-11 training SDs, `results/step3_feature_drift.csv`) far outside
  anything seen in training.
* Moderate MP3 (32-16 kbps) and quiet noise (30 dB) barely matter.
* The random forest is less extreme (its scores move less) but its accuracy also falls to chance.

### 3.3 Does the voice add anything beyond age? (`step4_covariates.py`)

Same speaker-grouped CV as step 2 (100 test folds), logistic regression; random forest
results are in `results/step4_covariates.csv` / `.json`. Models: **A** = age + sex,
**B** = 18 voice features, **C** = age + sex + voice. The only age window where the two
groups' ages are not significantly different is **55-80** (median 68 vs 68, p = 0.54),
but it keeps just **11 healthy vs 34 Parkinson's** speakers, so balanced accuracy
(chance = 0.50) is the fair measure there; plain accuracy is below the 75.6% you get by
always guessing "Parkinson's". 40-80 is shown for comparison only: ages still differ there.

| Subset | Model | Accuracy (SD across folds) | Balanced accuracy (SD) | Always guess larger group |
|---|---|---|---|---|
| All speakers (41 HC / 40 PD) | A: age + sex | 0.817 (0.089) | 0.817 (0.089) | 0.506 |
| All speakers (41 HC / 40 PD) | B: voice only | 0.606 (0.103) | 0.605 (0.103) | 0.506 |
| All speakers (41 HC / 40 PD) | C: age + sex + voice | 0.780 (0.096) | 0.780 (0.096) | 0.506 |
| Age-matched 55-80 (11 HC / 34 PD) | A: age + sex | 0.453 (0.162) | 0.390 (0.168) | 0.756 |
| Age-matched 55-80 (11 HC / 34 PD) | B: voice only | 0.580 (0.158) | 0.492 (0.184) | 0.756 |
| Age-matched 55-80 (11 HC / 34 PD) | C: age + sex + voice | 0.611 (0.152) | 0.513 (0.180) | 0.756 |
| Ages 40-80 (not matched) (32 HC / 37 PD) | A: age + sex | 0.772 (0.089) | 0.772 (0.090) | 0.536 |
| Ages 40-80 (not matched) (32 HC / 37 PD) | B: voice only | 0.597 (0.133) | 0.600 (0.134) | 0.536 |
| Ages 40-80 (not matched) (32 HC / 37 PD) | C: age + sex + voice | 0.732 (0.106) | 0.731 (0.106) | 0.536 |

**Adding voice to age does not improve on age alone.** With all speakers, C is lower than
A (balanced accuracy 0.78 vs 0.82; C better in only
4 of 20 repeats). In the age-matched 55-80 subset, C beats A only because A falls
below chance (0.39); C itself (0.51) and the voice-only model (0.49) are at chance.
Once age is removed, this dataset shows no detectable voice signal.

### 3.4 The audit on figshare (`audit_figshare.py`)

The audit reproduces all 11 numbers it shares with steps 2 and 4 (accuracies, balanced
accuracies and permutation p-values). Full report: `results/audit_figshare.html`. It adds
permutation tests for every model, now on balanced accuracy, and combined models:

| Model | All speakers: balanced accuracy (SD), p | Ages 55-80: balanced accuracy (SD), p |
|---|---|---|
| Voice only | 0.605 (0.103), p = 0.18 | 0.492 (0.184), p = 0.62 |
| Recording properties only | 0.691 (0.094), p = 0.002 | **0.765 (0.134), p = 0.018** |
| Age and sex only | 0.817 (0.089), p = 0.001 | 0.390 (0.168), p = 0.91 |
| Voice + recording | 0.654 (0.110), p = 0.003 | 0.563 (0.185), p = 0.33 |
| Age and sex + voice | 0.780 (0.096), p = 0.001 | 0.513 (0.180), p = 0.43 |
| Everything combined | 0.785 (0.105), p = 0.001 | 0.564 (0.193), p = 0.12 |

New finding: with age matched, **recording properties still predict the label while the voice
does not**. That points to a difference in how the two groups were recorded, though with 11
healthy speakers it is a hint, not proof. (Searching for an age range by itself, the audit
picks 55-90 rather than 55-80; the conclusions are the same.)

### 3.5 A smaller model (`step6_small_model.py`)

Logistic regression on 5 measures (mean pitch, pitch SD, jitter, shimmer, harmonics-to-noise
ratio) against the 18-feature model, on the same folds and the same degraded audio:

| | 18 features | 5 features |
|---|---|---|
| Balanced accuracy (SD across folds) | 0.605 (0.103) | 0.534 (0.119) |
| Permutation p | 0.18 | 0.31 |
| Mean score change, noise 20 dB / 10 dB | 0.20 / 0.35 | 0.10 / 0.23 |
| Labels flipped, noise 20 dB / 10 dB | 30% / 46% | 24% / 47% |
| Mean score change, MP3 8 kbps / 4 kHz | 0.43 / 0.39 | 0.03 / 0.02 |
| Spread between three parts of one clip (SD) | 0.126 | 0.068 |
| That spread relative to the spread between speakers | 0.50 | 0.49 |

**The smaller model did not fix the problem.** It resists compression and low bandwidth far
better, because those mainly shift the MFCCs it doesn't use. But it is less accurate (better in
only 1 of 20 repeats) and at chance. At 10 dB noise it flips as many labels and still flags 93%
of healthy speakers. Its steadier scores mostly reflect giving everyone similar scores.

The "three parts" row cuts 41 dataset clips into thirds. The parts share one breath, room and
phone, so it is a best case and **not** a repeat-recording result.

### 3.6 Repeat recordings (`step5_retest.py`): not done yet

There are no results, because the clips have not been recorded. To do it, save at least 9 clips
in each of `assets/retest_same/` (same room, device and distance) and `assets/retest_varied/`
(change one thing at a time), then run the script. Git ignores the audio. The results file holds
your scores, so decide whether you want it public before committing it.

### 3.7 A second dataset: MDVR-KCL (`step7_mdvr.py`)

Phone recordings of reading and conversation from King's College London. This is running speech,
so it has its own 22 features (pitch variation, pauses, loudness, voice quality, MFCCs), chosen
before seeing any results, and its own models. The vowel model is never applied to it. **The
dataset has no ages or sexes, so those comparisons were skipped.**

| Task (speakers) | Voice only | Recording properties only | Voice + recording |
|---|---|---|---|
| Reading aloud (21 HC, 16 PD) | 0.726 (0.151), p = 0.027 | 0.570 (0.165), p = 0.30 | 0.693 (0.136), p = 0.08 |
| Conversation (21 HC, 15 PD) | 0.664 (0.149), p = 0.040 | 0.664 (0.169), p = 0.07 | 0.674 (0.145), p = 0.048 |

(Balanced accuracy, SD across folds, permutation p.) Reading aloud is the most promising result
in this project, but it is not proof. There are 37 speakers, the p-values would not survive a
correction for running several tests, and age can't be ruled out. In conversation, recording
properties did as well as the voice.

### 3.8 Recording quality check (`quality.py`)

A clip gets no score if it has under 2 s of voice, more than 1% of samples at the loudness
limit, harmonics-to-noise ratio under 10 dB or background less than 20 dB below the voice, more
than 15 dB of loudness variation, or octave jumps in pitch. The limits sit between clean dataset
clips and copies with added noise and clipping. They are engineering limits, not clinical ones.

**The check would reject 40 of the 81 dataset clips** (20 of 41 healthy, 20 of 40 Parkinson's).
Uneven loudness rejects 2 healthy but 14 Parkinson's clips. An unsteady voice can look like a bad
recording, so a quality filter can quietly remove one group more than the other. The saved models
and results still use all 81 clips.

### 3.9 App (`app.py`)

`.venv/bin/streamlit run app.py` (dark theme and fonts in `.streamlit/config.toml`). The
design is deliberately restrained: no emoji or icons, one green accent, neutral grays,
8px spacing steps and 12px card corners.

* **Header:** title, subtitle and a thin single-line notice, "Research prototype, not a
  diagnosis. Trained on 81 telephone recordings." The same line is pinned, muted, to the
  bottom of the window.
* **Record:** one clip, or **three clips and average**, which scores each clip and shows the
  average and range. Every clip first goes through the quality check; one that fails gets advice
  on what to fix and no score on any tab. Until the visitor records, the page shows
  **computer-generated** vowels (`make_sample.py`), labelled as such. Nobody's voice is in them.
* **Your voice vs. dataset:** a **score range** (5th-95th percentile over 100 bootstrap
  models) on the same axis as all 81 dataset speakers scored *held out*, with a
  plain-language explanation that never gives a verdict, a note that in this dataset the
  score mostly reflects age and recording quality, and each voice feature against the
  healthy and Parkinson's distributions.
* **Noise test:** choose noise / MP3 / low bandwidth and a severity; audio, waveform,
  spectrogram and score update side by side with the original.
* **Reliability:** the spread between your three clips, the repeat-recording study (or a note that
  it hasn't been done), the 5- vs 18-feature comparison, and how strict the quality check is.
* **Evaluation:** accuracy for voice, recording properties, age and chance (step 2); Models A/B/C
  (step 4); and the audits of both datasets, with the full reports to download. The sentences
  are generated from the numbers, so they always describe what the results show.
* **Advanced** (collapsed, bottom of page): logistic regression or random forest, a
  diagnostic line showing whether temporary audio files go to RAM or disk on this host,
  and an optional **age-aware demo**. It takes age and sex (not stored or logged) and
  scores the current recording with Model C from step 4 (age + sex + voice), trained in advance
  by `build_model_c.py`. It also shows the same recording at ages 30, 50 and 70, which makes
  plain that age drives the score. It is labelled as a demonstration, not a prediction, and does
  not change the main score. There are no medical-history inputs.
* **Errors are handled with plain messages:** empty files, unsupported types, unreadable
  files, silence and clips under 0.5 s. Recordings over 30 s are trimmed.
* **Delete my audio:** once audio is loaded, a button directly under the recorder removes the
  visitor's recording and every cached analysis of it from the app's memory, resets the
  recorder/uploader, and shows a confirmation. Other visitors' data is untouched.
* **Privacy:** "Audio is used only for this analysis and is not stored permanently."
  Audio is held in memory (cached for at most an hour, removable with "Delete my audio").
  ffmpeg needs files, so conversion uses a temporary folder that is deleted immediately:
  in RAM (`/dev/shm`) where the host provides it, otherwise the system temp folder on disk
  (e.g. on macOS). The Advanced section shows which applies.
* URL options for demos: `?tab=2` to `?tab=5` opens a tab.

## 4. Limitations

1. **Tiny dataset.** 81 speakers. Fold-to-fold accuracy ranges over ±10-13 points; a
   single 80/20 split could report anything from ~40% to ~85%.
2. **Age confound.** Controls are ~20 years younger; age alone beats every voice model.
   Voices change with age, so any voice difference may be an age difference. The 40-80
   subset is still unbalanced (median 51 vs 68). The truly age-matched 55-80 subset has
   only 11 healthy speakers, and there no model beats chance (section 3.3). A proper
   study would recruit age-matched controls.
3. **Recording-setup confound.** Each participant used their own phone. Recording-only
   features beat the voice features, and the two groups' IDs and age formats differ,
   suggesting separate collection pipelines. All files were peak-normalised and trimmed,
   which hides some of this but not all.
4. **One vocal task.** A sustained /a/ only. Parkinson's affects speech in many ways
   (prosody, articulation, rate) that a vowel can't capture.
5. **Telephone audio.** 8 kHz, 0-4 kHz bandwidth: much less detail than research-grade
   recordings (often 44.1 kHz, head-mounted microphone, quiet booth).
6. **Short recordings.** Median ~3 s, 18 under 2 s of voicing. Jitter and shimmer
   are noisy on short samples. Ten speakers have pitch SD > 20 Hz, which for a steady vowel
   probably means pitch-tracking (octave) errors.
7. **No clinical information.** Disease stage, medication state and time since diagnosis
   are unknown.
8. **No external validation.** All numbers come from cross-validation within each
   dataset. MDVR-KCL is a second dataset, not a test of the vowel model. No clinical validation.
9. **Live recordings differ from training.** Laptop/phone microphones, rooms and browser
   processing (noise suppression, auto-gain) are all different, and step 3 shows the
   model is sensitive to exactly these things.

## 5. Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install ffmpeg
.venv/bin/python step1_extract_features.py     # ~1 min
.venv/bin/python step2_train_evaluate.py       # ~10 min (permutation tests)
.venv/bin/python step3_robustness.py           # ~2 min first run
.venv/bin/python step4_covariates.py           # ~3 min
.venv/bin/python build_model_c.py              # the app's age demo
.venv/bin/python quality.py                    # how many dataset clips fail the quality check
.venv/bin/python audit_figshare.py             # ~1 min, checks the audit against steps 2 and 4
.venv/bin/python step5_retest.py               # needs your own repeat recordings
.venv/bin/python step6_small_model.py          # ~20 s
.venv/bin/python step7_mdvr.py                 # ~2 min, needs MDVR-KCL in data/mdvr_kcl/
.venv/bin/streamlit run app.py
```
Tested on macOS (Apple M2), Python 3.13, CPU only. Random seeds are fixed in `common.py`.

## 6. Live app (Streamlit Community Cloud)

The repository is ready to deploy as-is:

* `requirements.txt`: Python packages (pinned).
* `packages.txt`: system packages the host installs (`ffmpeg`, `libsndfile1`).
* `.streamlit/config.toml`: theme.
* `models/*.joblib` and `results/features.csv`: the trained models and the training features the
  app compares against (numbers only, no audio, no ages or sexes).
* `assets/sample*.wav`: computer-generated vowels, the only audio files in the repository.
* All dataset audio and the spreadsheet with ages and sexes stay in `data/`, which is git-ignored
  (as are `*.xlsx`, `*.zip` and every other `*.wav`). Download them to re-run the analysis.

Earlier versions of this repository included one dataset recording as the sample, and participants'
ages and sexes in `results/features.csv`. Both were removed, but they remain in the Git history.

Deploy: share.streamlit.io → *Create app* → pick this repo, branch `main`, main file
`app.py` → *Advanced settings* → Python **3.13** → *Deploy*.

Visitors' audio is held in memory (cached for at most an hour and removable with
"Delete my audio"). ffmpeg's temporary files are deleted immediately and go in RAM
(`/dev/shm`) where the host provides it; check the Advanced section on the live app.

## Citations

* **Dataset / original study:** Iyer A, Kemp A, Rahmatallah Y, Pillai L, Glover A, Prior F,
  Larson-Prior L, Virmani T. *A machine learning method to process voice samples for
  identification of Parkinson's disease.* Scientific Reports 13, 20615 (2023).
  Recordings on figshare: Prior F, Virmani T, Iyer A, et al. *Voice Samples for Patients with
  Parkinson's Disease and Healthy Controls* (2023). https://doi.org/10.6084/m9.figshare.23849127.v1
  (The figshare record lists no license, so no recording from it is included here.)
* **MDVR-KCL:** *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early
  and advanced Parkinson's disease patients and healthy controls* (2019). Zenodo, CC BY 4.0.
  https://zenodo.org/records/2867216
* **Praat:** Boersma P, Weenink D. *Praat: doing phonetics by computer* (version 6.1.38). https://www.praat.org
* **Parselmouth:** Jadoul Y, Thompson B, de Boer B. *Introducing Parselmouth: A Python
  interface to Praat.* Journal of Phonetics 71, 1-15 (2018).
* **scikit-learn:** Pedregosa F et al. *Scikit-learn: Machine learning in Python.* JMLR 12, 2825-2830 (2011).
* **FFmpeg** (https://ffmpeg.org) and **LAME** MP3 encoder (https://lame.sourceforge.io).
* Little MA, McSharry PE, Hunter EJ, Spielman J, Ramig LO. *Suitability of dysphonia
  measurements for telemonitoring of Parkinson's disease.* IEEE Trans Biomed Eng 56(4),
  1015-1022 (2009).
* Tsanas A, Little MA, McSharry PE, Ramig LO. *Novel speech signal processing algorithms
  for high-accuracy classification of Parkinson's disease.* IEEE Trans Biomed Eng 59(5),
  1264-1271 (2012).
* Rusz J, Cmejla R, Ruzickova H, Ruzicka E. *Quantitative acoustic measurements for
  characterization of speech and voice disorders in early untreated Parkinson's disease.*
  J Acoust Soc Am 129(1), 350-367 (2011).
* Chaibub Neto E et al. *Detecting the impact of subject characteristics on machine
  learning-based diagnostic applications.* npj Digital Medicine 2, 99 (2019). (Why
  speaker-grouped validation matters.)
* Saeb S, Lonini L, Jayaraman A, Mohr DC, Kording KP. *The need to approximate the
  use-case in clinical machine learning.* GigaScience 6(5) (2017).
* Ojala M, Garriga GC. *Permutation tests for studying classifier performance.* JMLR 11,
  1833-1863 (2010).

*Citations were written from memory. Check each one against the original before submitting.*

---
**Research prototype, not a diagnosis.**
