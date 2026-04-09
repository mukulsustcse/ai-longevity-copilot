from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

EHR_PATH = RAW_DATA_DIR / "ehr_records.csv"
LIFESTYLE_PATH = RAW_DATA_DIR / "lifestyle_survey.csv"
WEARABLE_PATH = RAW_DATA_DIR / "wearable_telemetry_1.csv"

OUTPUT_PATH = PROCESSED_DATA_DIR / "patient_features.csv"


def ensure_output_dir() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def min_max_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    min_v = s.min()
    max_v = s.max()

    if pd.isna(min_v) or pd.isna(max_v) or min_v == max_v:
        return pd.Series(50.0, index=s.index)

    scaled = (s - min_v) / (max_v - min_v)
    if not higher_is_better:
        scaled = 1.0 - scaled

    return (scaled * 100).clip(0, 100)


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    std = s.std()
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def classify_risk(score: float) -> str:
    if score >= 75:
        return "Low"
    if score >= 50:
        return "Moderate"
    return "High"


def first_token(text: str) -> str:
    if pd.isna(text):
        return ""
    return str(text).split("|")[0].strip()


def count_pipe_items(text: str) -> int:
    if pd.isna(text) or str(text).strip() == "" or str(text).lower() == "none":
        return 0
    return len([x for x in str(text).split("|") if x.strip()])


def build_wearable_features(wearable: pd.DataFrame) -> pd.DataFrame:
    wearable = wearable.copy()
    wearable["date"] = pd.to_datetime(wearable["date"])
    wearable = wearable.sort_values(["patient_id", "date"])

    def recent_mean(series: pd.Series, n: int = 7) -> float:
        return series.tail(n).mean()

    def previous_mean(series: pd.Series, start: int = 14, end: int = 7) -> float:
        return series.iloc[-start:-end].mean()

    agg = wearable.groupby("patient_id").agg(
        resting_hr_mean=("resting_hr_bpm", "mean"),
        resting_hr_std=("resting_hr_bpm", "std"),
        resting_hr_min=("resting_hr_bpm", "min"),
        resting_hr_max=("resting_hr_bpm", "max"),

        hrv_mean=("hrv_rmssd_ms", "mean"),
        hrv_std=("hrv_rmssd_ms", "std"),

        steps_mean=("steps", "mean"),
        steps_std=("steps", "std"),
        steps_min=("steps", "min"),
        steps_max=("steps", "max"),

        active_minutes_mean=("active_minutes", "mean"),
        active_minutes_std=("active_minutes", "std"),

        sleep_duration_mean=("sleep_duration_hrs", "mean"),
        sleep_duration_std=("sleep_duration_hrs", "std"),

        sleep_quality_mean=("sleep_quality_score", "mean"),
        sleep_quality_std=("sleep_quality_score", "std"),

        deep_sleep_mean=("deep_sleep_pct", "mean"),
        spo2_mean=("spo2_avg_pct", "mean"),
        calories_mean=("calories_burned_kcal", "mean"),
    ).reset_index()

    recent = wearable.groupby("patient_id").agg(
        resting_hr_last7=("resting_hr_bpm", recent_mean),
        hrv_last7=("hrv_rmssd_ms", recent_mean),
        steps_last7=("steps", recent_mean),
        active_minutes_last7=("active_minutes", recent_mean),
        sleep_duration_last7=("sleep_duration_hrs", recent_mean),
        sleep_quality_last7=("sleep_quality_score", recent_mean),
        deep_sleep_last7=("deep_sleep_pct", recent_mean),
    ).reset_index()

    previous = wearable.groupby("patient_id").agg(
        resting_hr_prev7=("resting_hr_bpm", previous_mean),
        hrv_prev7=("hrv_rmssd_ms", previous_mean),
        steps_prev7=("steps", previous_mean),
        active_minutes_prev7=("active_minutes", previous_mean),
        sleep_duration_prev7=("sleep_duration_hrs", previous_mean),
        sleep_quality_prev7=("sleep_quality_score", previous_mean),
        deep_sleep_prev7=("deep_sleep_pct", previous_mean),
    ).reset_index()

    merged = agg.merge(recent, on="patient_id", how="left").merge(previous, on="patient_id", how="left")

    merged["resting_hr_change_7d"] = merged["resting_hr_last7"] - merged["resting_hr_prev7"]
    merged["hrv_change_7d"] = merged["hrv_last7"] - merged["hrv_prev7"]
    merged["steps_change_7d"] = merged["steps_last7"] - merged["steps_prev7"]
    merged["active_minutes_change_7d"] = merged["active_minutes_last7"] - merged["active_minutes_prev7"]
    merged["sleep_duration_change_7d"] = merged["sleep_duration_last7"] - merged["sleep_duration_prev7"]
    merged["sleep_quality_change_7d"] = merged["sleep_quality_last7"] - merged["sleep_quality_prev7"]
    merged["deep_sleep_change_7d"] = merged["deep_sleep_last7"] - merged["deep_sleep_prev7"]

    return merged


def build_risk_flags(row: pd.Series) -> str:
    flags = []

    if row["resting_hr_last7"] > 85:
        flags.append("Elevated resting heart rate")
    if row["hrv_last7"] < 25:
        flags.append("Low HRV / stress-load signal")
    if row["steps_last7"] < 5000:
        flags.append("Low recent activity")
    if row["active_minutes_last7"] < 15:
        flags.append("Low active minutes")
    if row["sleep_duration_last7"] < 6.5:
        flags.append("Short sleep duration")
    if row["sleep_quality_last7"] < 55:
        flags.append("Poor sleep quality")
    if row["stress_level"] >= 8:
        flags.append("High self-reported stress")
    if row["sedentary_hrs_day"] >= 10:
        flags.append("High sedentary time")
    if row["sbp_mmhg"] >= 140:
        flags.append("High systolic blood pressure")
    if row["hba1c_pct"] >= 6.5:
        flags.append("Elevated HbA1c")
    if row["crp_mg_l"] >= 3:
        flags.append("Elevated inflammation marker")
    if row["bmi"] >= 30:
        flags.append("Obesity risk")
    if row["bio_age_gap"] >= 5:
        flags.append("Biological age above chronological age")

    if not flags:
        return "No major flags"

    return " | ".join(flags)


def main() -> None:
    ensure_output_dir()

    ehr = pd.read_csv(EHR_PATH)
    lifestyle = pd.read_csv(LIFESTYLE_PATH)
    wearable = pd.read_csv(WEARABLE_PATH)

    lifestyle["survey_date"] = pd.to_datetime(lifestyle["survey_date"])

    wearable_features = build_wearable_features(wearable)

    df = (
        ehr.merge(lifestyle, on="patient_id", how="left", suffixes=("", "_survey"))
           .merge(wearable_features, on="patient_id", how="left")
    )

    # basic cleanup / harmonization
    df["medications"] = df["medications"].fillna("none")
    df["primary_condition"] = df["chronic_conditions"].apply(first_token)
    df["n_medications"] = df["medications"].apply(count_pipe_items)
    df["bmi_calc"] = df["weight_kg"] / ((df["height_cm"] / 100.0) ** 2)

    # dimension 1: Sleep & Recovery
    df["sleep_score"] = (
        0.30 * min_max_score(df["sleep_duration_mean"], higher_is_better=True) +
        0.30 * min_max_score(df["sleep_quality_mean"], higher_is_better=True) +
        0.20 * min_max_score(df["deep_sleep_mean"], higher_is_better=True) +
        0.20 * min_max_score(df["hrv_mean"], higher_is_better=True)
    ).round(1)

    # dimension 2: Cardiovascular Fitness
    df["cardio_score"] = (
        0.30 * min_max_score(df["resting_hr_mean"], higher_is_better=False) +
        0.25 * min_max_score(df["hrv_mean"], higher_is_better=True) +
        0.20 * min_max_score(df["steps_mean"], higher_is_better=True) +
        0.15 * min_max_score(df["active_minutes_mean"], higher_is_better=True) +
        0.10 * min_max_score(df["spo2_mean"], higher_is_better=True)
    ).round(1)

    # dimension 3: Lifestyle & Behavioral Risk
    df["lifestyle_score"] = (
        0.20 * min_max_score(df["diet_quality_score"], higher_is_better=True) +
        0.15 * min_max_score(df["fruit_veg_servings_daily"], higher_is_better=True) +
        0.15 * min_max_score(df["exercise_sessions_weekly"], higher_is_better=True) +
        0.15 * min_max_score(df["sedentary_hrs_day"], higher_is_better=False) +
        0.15 * min_max_score(df["stress_level"], higher_is_better=False) +
        0.10 * min_max_score(df["mental_wellbeing_who5"], higher_is_better=True) +
        0.10 * min_max_score(df["sleep_satisfaction"], higher_is_better=True)
    ).round(1)

    # dimension 4: Biological Age proxy
    df["bio_age_health_score"] = (
        0.15 * min_max_score(df["bmi"], higher_is_better=False) +
        0.15 * min_max_score(df["sbp_mmhg"], higher_is_better=False) +
        0.10 * min_max_score(df["dbp_mmhg"], higher_is_better=False) +
        0.10 * min_max_score(df["hba1c_pct"], higher_is_better=False) +
        0.10 * min_max_score(df["fasting_glucose_mmol"], higher_is_better=False) +
        0.10 * min_max_score(df["crp_mg_l"], higher_is_better=False) +
        0.10 * min_max_score(df["ldl_mmol"], higher_is_better=False) +
        0.10 * min_max_score(df["hdl_mmol"], higher_is_better=True) +
        0.10 * min_max_score(df["hrv_mean"], higher_is_better=True)
    ).round(1)

    # biological age estimate (MVP proxy, not clinical model)
    df["biological_age_est"] = (
        df["age"] + (zscore(100 - df["bio_age_health_score"]) * 4.0)
    ).round(1)
    df["bio_age_gap"] = (df["biological_age_est"] - df["age"]).round(1)

    # master score
    df["longevity_score"] = (
        0.25 * df["sleep_score"] +
        0.25 * df["cardio_score"] +
        0.25 * df["lifestyle_score"] +
        0.25 * df["bio_age_health_score"]
    ).round(1)

    df["overall_risk_level"] = df["longevity_score"].apply(classify_risk)
    df["risk_flags"] = df.apply(build_risk_flags, axis=1)

    # recommended next best action
    def next_best_action(row: pd.Series) -> str:
        if row["sbp_mmhg"] >= 140 or row["cardio_score"] < 55:
            return "Recommend cardiovascular diagnostic package"
        if row["hba1c_pct"] >= 6.5 or row["fasting_glucose_mmol"] >= 7.0:
            return "Recommend metabolic health screening"
        if row["sleep_score"] < 55:
            return "Recommend sleep and recovery assessment"
        if row["lifestyle_score"] < 55:
            return "Recommend lifestyle coaching program"
        return "Recommend annual preventive longevity check"

    df["next_best_action"] = df.apply(next_best_action, axis=1)

    # keep output explainable
    key_columns = [
        "patient_id", "age", "sex", "country",
        "bmi", "bmi_calc",
        "n_chronic_conditions", "n_medications", "primary_condition",
        "sbp_mmhg", "dbp_mmhg", "hba1c_pct", "fasting_glucose_mmol", "crp_mg_l",
        "resting_hr_mean", "resting_hr_last7", "resting_hr_change_7d",
        "hrv_mean", "hrv_last7", "hrv_change_7d",
        "steps_mean", "steps_last7", "steps_change_7d",
        "active_minutes_mean", "active_minutes_last7", "active_minutes_change_7d",
        "sleep_duration_mean", "sleep_duration_last7", "sleep_duration_change_7d",
        "sleep_quality_mean", "sleep_quality_last7", "sleep_quality_change_7d",
        "deep_sleep_mean", "deep_sleep_last7", "deep_sleep_change_7d",
        "spo2_mean",
        "diet_quality_score", "fruit_veg_servings_daily", "exercise_sessions_weekly",
        "sedentary_hrs_day", "stress_level", "sleep_satisfaction", "mental_wellbeing_who5",
        "sleep_score", "cardio_score", "lifestyle_score", "bio_age_health_score",
        "biological_age_est", "bio_age_gap", "longevity_score",
        "overall_risk_level", "risk_flags", "next_best_action"
    ]

    df_out = df[key_columns].copy()
    df_out.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved:")
    print(OUTPUT_PATH)
    print("\nOutput shape:")
    print(df_out.shape)

    print("\nPreview:")
    print(
        df_out[
            [
                "patient_id", "age", "sleep_score", "cardio_score",
                "lifestyle_score", "bio_age_health_score",
                "biological_age_est", "bio_age_gap",
                "longevity_score", "overall_risk_level", "next_best_action"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nRisk distribution:")
    print(df_out["overall_risk_level"].value_counts().to_string())

    print("\nTop next best actions:")
    print(df_out["next_best_action"].value_counts().to_string())


if __name__ == "__main__":
    main()