"""Prediction code for the salary predictor page.

Copied from Phase 6, 7.1 and 11.3 of the notebook. The saved model file holds only the trained
LightGBM/CatBoost models and their settings, not these functions, so they must live here.
Keep them identical to the notebook.
"""
import numpy as np
import pandas as pd

NUMERIC_INPUTS = ["YEAR", "AGE", "WKSWORK1", "UHRSWORKLY"]


def add_features(data):
    data = data.copy()
    data["TOTAL_HOURS"] = data["WKSWORK1"] * data["UHRSWORKLY"]
    data["IS_FULL_YEAR"] = (data["WKSWORK1"] >= 50).astype(int)
    data["OVERTIME_HOURS"] = np.maximum(0, data["UHRSWORKLY"] - 40)
    return data


def to_lgb(frame, lgb_categories):
    frame = frame.copy()
    for col, cats in lgb_categories.items():
        frame[col] = pd.Categorical(frame[col], categories=cats)
    return frame


def predict_log(model, frame):
    f = frame[model["features"]]
    return (model["w_lgb"] * model["lgb_model"].predict(to_lgb(f, model["lgb_categories"]))
            + (1 - model["w_lgb"]) * model["cb_model"].predict(f))


def predict_one(person, model):
    needed = [c for c in model["cat_features"]] + NUMERIC_INPUTS
    missing = [field for field in needed if field not in person]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    row = add_features(pd.DataFrame([person]))[model["features"]].copy()
    row[model["cat_features"]] = row[model["cat_features"]].astype(int)
    log_pred = predict_log(model, row)
    return {
        "median_estimate": float(np.expm1(log_pred).item()),
        "mean_estimate": float((np.exp(log_pred) * model["smearing_factor"] - 1).item()),
    }


def predict_all(person, bundle):
    """Three predictions for one person (no SEX needed): as a woman, as a man, ignoring sex."""
    as_woman = predict_one({**person, "SEX": 2}, bundle["market"])
    as_man = predict_one({**person, "SEX": 1}, bundle["market"])
    ignoring_sex = predict_one(person, bundle["blind"])
    return {
        "as_woman": as_woman, "as_man": as_man, "ignoring_sex": ignoring_sex,
        "woman_vs_man_pct": 100 * (as_woman["median_estimate"] / as_man["median_estimate"] - 1),
    }
