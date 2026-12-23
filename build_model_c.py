"""
Build models/model_c.joblib: Model C from step 4 (age + sex + 18 voice features).

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Only the app's optional age demo uses it. It is trained here, on the computer that has
the figshare spreadsheet, so the public app never needs participants' ages or sexes.
Same settings and score-range method as the main score (100 bootstrap models for
logistic regression, 30 for random forest). Run after step 1.
"""

import joblib
from sklearn.utils import resample

from common import make_model
from features import FEATURE_COLUMNS
from step1_extract_features import load_features_with_demographics

COLUMNS = ["age", "sex_male"] + FEATURE_COLUMNS


def main():
    df = load_features_with_demographics()
    df["sex_male"] = (df["sex"] == "M").astype(int)
    X, y = df[COLUMNS].to_numpy(float), df["label"].to_numpy()
    models = {m: {"full": make_model(m).fit(X, y),
                  "bootstrap": [make_model(m).fit(*resample(X, y, stratify=y, random_state=b))
                                for b in range(n)]}
              for m, n in (("logreg", 100), ("rf", 30))}
    joblib.dump({"feature_columns": COLUMNS, "models": models,
                 "age_range": (int(df.age.min()), int(round(df.age.max())))},
                "models/model_c.joblib", compress=3)
    print("Saved models/model_c.joblib")


if __name__ == "__main__":
    main()
