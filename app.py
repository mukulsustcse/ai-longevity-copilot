from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "patient_features.csv"

st.set_page_config(
    page_title="AI Longevity Copilot",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #0b1220 0%, #0e1628 100%);
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background-color: #0b1220;
    }

    [data-testid="stMetric"] {
        background: #111827;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #1f2937;
    }

    h1, h2, h3 {
        color: #e5e7eb;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #1f2937;
    }

    textarea {
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def risk_color(risk_level: str) -> str:
    if risk_level == "Low":
        return "#10b981"
    if risk_level == "Moderate":
        return "#f59e0b"
    return "#ef4444"


def make_recommendations(row: pd.Series) -> list[str]:
    recs = []

    if row["sleep_score"] < 55:
        recs.append("Improve sleep regularity with a fixed bedtime and lower evening screen exposure.")
    if row["cardio_score"] < 55:
        recs.append("Increase cardiovascular activity through more daily steps and moderate weekly exercise.")
    if row["lifestyle_score"] < 55:
        recs.append("Improve lifestyle habits by reducing sedentary time and increasing nutrition quality.")
    if row["bio_age_gap"] > 3:
        recs.append("Prioritize interventions that reduce biological age gap, especially recovery and cardiometabolic health.")
    if row["stress_level"] >= 8:
        recs.append("Introduce stress recovery routines to protect resilience and long-term health.")
    if row["sbp_mmhg"] >= 140:
        recs.append("Start structured blood pressure monitoring and consider cardiovascular screening.")
    if row["hba1c_pct"] >= 6.5:
        recs.append("Consider metabolic screening and nutrition-focused prevention.")
    if row["steps_last7"] < 5000:
        recs.append("Increase daily walking consistency with small progressive targets.")
    if row["sleep_duration_last7"] < 6.5:
        recs.append("Protect sleep duration to improve recovery, stress resilience, and cardiovascular health.")

    if not recs:
        recs.append("Maintain current habits and continue preventive monitoring to stay on a healthy trajectory.")

    return recs


def make_commercial_touchpoints(row: pd.Series) -> list[str]:
    offers = []

    if row["sbp_mmhg"] >= 140 or row["cardio_score"] < 55:
        offers.append("Cardiovascular diagnostic package")
    if row["hba1c_pct"] >= 6.5 or row["fasting_glucose_mmol"] >= 7.0:
        offers.append("Metabolic health screening")
    if row["sleep_score"] < 55:
        offers.append("Sleep and recovery assessment")
    if row["lifestyle_score"] < 55:
        offers.append("Nutrition and lifestyle coaching")
    if row["crp_mg_l"] >= 3:
        offers.append("Inflammation-focused preventive review")

    if not offers:
        offers.append("Annual preventive longevity screening")

    return offers


def make_ai_coach_message(row: pd.Series) -> str:
    domain_scores = {
        "Sleep & Recovery": row["sleep_score"],
        "Cardiovascular Fitness": row["cardio_score"],
        "Lifestyle & Behavioral Risk": row["lifestyle_score"],
        "Biological Age Health": row["bio_age_health_score"],
    }
    priority_domain = min(domain_scores, key=domain_scores.get)

    return f"""
Patient {row['patient_id']} longevity snapshot

Overall longevity score: {row['longevity_score']:.1f}
Overall risk level: {row['overall_risk_level']}
Biological age estimate: {row['biological_age_est']:.1f}
Chronological age: {row['age']}
Biological age gap: {row['bio_age_gap']:.1f}

Priority area:
{priority_domain}

Interpretation:
The patient’s weakest dimension should be addressed first because it is the fastest lever for overall health improvement.

Risk flags:
{row['risk_flags']}
""".strip()


def build_why_recommendation(row: pd.Series) -> list[str]:
    reasons = []

    if row["sbp_mmhg"] >= 140:
        reasons.append("Elevated blood pressure suggests cardiovascular risk.")
    if row["hba1c_pct"] >= 6.5:
        reasons.append("Elevated HbA1c suggests metabolic risk.")
    if row["sleep_score"] < 55:
        reasons.append("Low sleep and recovery score reduces resilience.")
    if row["steps_last7"] < 5000:
        reasons.append("Low recent activity suggests insufficient movement.")
    if row["cardio_score"] < 55:
        reasons.append("Low cardiovascular fitness score signals lower reserve capacity.")
    if row["bio_age_gap"] > 2:
        reasons.append("Biological age exceeds chronological age, indicating accelerated health risk.")
    if row["stress_level"] >= 8:
        reasons.append("High self-reported stress can negatively affect recovery and long-term health.")

    if not reasons:
        reasons.append("No major adverse drivers detected beyond routine prevention needs.")

    return reasons


def estimate_revenue(action: str) -> int:
    revenue_map = {
        "Recommend cardiovascular diagnostic package": 250,
        "Recommend lifestyle coaching program": 120,
        "Recommend annual preventive longevity check": 180,
        "Recommend sleep and recovery assessment": 90,
        "Recommend metabolic health screening": 200,
    }
    return revenue_map.get(action, 100)


def main() -> None:
    st.title("AI Longevity Copilot")
    st.caption("From fragmented health data to proactive, personalized prevention")

    if not DATA_PATH.exists():
        st.error(f"Missing data file: {DATA_PATH}")
        st.stop()

    df = load_data()

    st.sidebar.header("Patient Selection")
    patient_ids = sorted(df["patient_id"].unique().tolist())
    selected_patient_id = st.sidebar.selectbox("Choose patient", patient_ids)
    patient = df[df["patient_id"] == selected_patient_id].iloc[0]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Patient Overview")
    st.sidebar.write(f"**Patient ID:** {patient['patient_id']}")
    st.sidebar.write(f"**Age:** {patient['age']}")
    st.sidebar.write(f"**Sex:** {patient['sex']}")
    st.sidebar.write(f"**Country:** {patient['country']}")
    st.sidebar.write(f"**Primary condition:** {patient['primary_condition']}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Longevity Score", f"{patient['longevity_score']:.1f}")
    m2.metric("Risk Level", patient["overall_risk_level"])
    m3.metric("Biological Age", f"{patient['biological_age_est']:.1f}")
    m4.metric("Actual Age", int(patient["age"]))
    m5.metric("Bio Age Gap", f"{patient['bio_age_gap']:.1f}")

    if patient["overall_risk_level"] == "High":
        st.error("⚠️ High Risk — immediate preventive intervention recommended")
    elif patient["overall_risk_level"] == "Moderate":
        st.warning("⚠️ Moderate Risk — preventive action should be prioritized")
    else:
        st.success("✅ Low Risk — healthy trajectory with preventive monitoring")

    st.markdown("---")

    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("Core Longevity Dimensions")

        score_df = pd.DataFrame(
            {
                "Dimension": [
                    "Sleep & Recovery",
                    "Cardiovascular Fitness",
                    "Lifestyle & Behavioral Risk",
                    "Biological Age Health",
                ],
                "Score": [
                    patient["sleep_score"],
                    patient["cardio_score"],
                    patient["lifestyle_score"],
                    patient["bio_age_health_score"],
                ],
            }
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh(score_df["Dimension"], score_df["Score"])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score")
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Clinical + Wearable Summary")
        summary_df = pd.DataFrame(
            {
                "Metric": [
                    "BMI",
                    "SBP",
                    "DBP",
                    "HbA1c",
                    "Fasting Glucose",
                    "CRP",
                    "Resting HR Mean",
                    "Resting HR Last 7d",
                    "HRV Mean",
                    "Steps Mean",
                    "Steps Last 7d",
                    "Active Minutes Mean",
                    "Sleep Duration Mean",
                    "Sleep Quality Mean",
                    "SpO2 Mean",
                ],
                "Value": [
                    patient["bmi"],
                    patient["sbp_mmhg"],
                    patient["dbp_mmhg"],
                    patient["hba1c_pct"],
                    patient["fasting_glucose_mmol"],
                    patient["crp_mg_l"],
                    patient["resting_hr_mean"],
                    patient["resting_hr_last7"],
                    patient["hrv_mean"],
                    patient["steps_mean"],
                    patient["steps_last7"],
                    patient["active_minutes_mean"],
                    patient["sleep_duration_mean"],
                    patient["sleep_quality_mean"],
                    patient["spo2_mean"],
                ],
            }
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        st.subheader("Behavioral Profile")
        behavior_df = pd.DataFrame(
            {
                "Metric": [
                    "Diet Quality Score",
                    "Fruit/Veg Servings Daily",
                    "Exercise Sessions Weekly",
                    "Sedentary Hours Day",
                    "Stress Level",
                    "Sleep Satisfaction",
                    "Mental Wellbeing WHO-5",
                ],
                "Value": [
                    patient["diet_quality_score"],
                    patient["fruit_veg_servings_daily"],
                    patient["exercise_sessions_weekly"],
                    patient["sedentary_hrs_day"],
                    patient["stress_level"],
                    patient["sleep_satisfaction"],
                    patient["mental_wellbeing_who5"],
                ],
            }
        )
        st.dataframe(behavior_df, width="stretch", hide_index=True)

    with right:
        st.subheader("Risk Flags")
        flags = [f.strip() for f in str(patient["risk_flags"]).split("|")]
        shown_flag = False

        for f in flags:
            if f == "" or f == "No major flags":
                continue
            shown_flag = True
            st.markdown(
                f"""
                <div style="
                    background:#111827;
                    padding:12px 14px;
                    margin-bottom:10px;
                    border-radius:10px;
                    border-left:5px solid {risk_color(patient["overall_risk_level"])};
                    color:#f3f4f6;
                    font-size:15px;
                    line-height:1.4;
                ">
                    ⚠️ {f}
                </div>
                """,
                unsafe_allow_html=True,
            )

        if not shown_flag:
            st.success("✅ No major risk signals detected")

        st.subheader("AI Health Coach")
        st.text_area(
            "Coach Output",
            value=make_ai_coach_message(patient),
            height=220,
        )

        st.subheader("Recommended Actions")
        for rec in make_recommendations(patient):
            st.write(f"- {rec}")

        st.subheader("Why this recommendation?")
        for reason in build_why_recommendation(patient):
            st.write(f"• {reason}")

        st.subheader("Relevant Preventive Offers")
        for offer in make_commercial_touchpoints(patient):
            st.write(f"- {offer}")

        st.markdown("### 🎯 Next Best Action")
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(90deg, #065f46, #047857);
                padding:16px 18px;
                border-radius:12px;
                font-size:16px;
                font-weight:600;
                color:white;
                margin-top:8px;
            ">
                {patient["next_best_action"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Revenue Opportunity")
        revenue = estimate_revenue(patient["next_best_action"])
        st.metric("Estimated Revenue (€)", revenue)

    st.markdown("---")

    st.subheader("7-Day Change Indicators")
    change_df = pd.DataFrame(
        {
            "Metric": [
                "Resting HR Change 7d",
                "HRV Change 7d",
                "Steps Change 7d",
                "Active Minutes Change 7d",
                "Sleep Duration Change 7d",
                "Sleep Quality Change 7d",
                "Deep Sleep Change 7d",
            ],
            "Value": [
                patient["resting_hr_change_7d"],
                patient["hrv_change_7d"],
                patient["steps_change_7d"],
                patient["active_minutes_change_7d"],
                patient["sleep_duration_change_7d"],
                patient["sleep_quality_change_7d"],
                patient["deep_sleep_change_7d"],
            ],
        }
    )
    st.dataframe(change_df, width="stretch", hide_index=True)

    st.markdown("---")

    st.subheader("Population Snapshot")
    p1, p2, p3 = st.columns(3)
    p1.metric("Patients", len(df))
    p2.metric("High Risk", int((df["overall_risk_level"] == "High").sum()))
    p3.metric("Moderate/Low Risk", int((df["overall_risk_level"] != "High").sum()))


if __name__ == "__main__":
    main()