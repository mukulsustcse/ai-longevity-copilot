from pathlib import Path
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "patient_features.csv"


st.set_page_config(
    page_title="AI Longevity Copilot",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


def make_recommendations(row: pd.Series) -> list[str]:
    recs = []

    if row["sleep_score"] < 55:
        recs.append("Improve sleep regularity: keep a fixed bedtime and reduce screen exposure 60 minutes before sleep.")
    if row["cardio_score"] < 55:
        recs.append("Increase cardiovascular activity: aim for 7,500–10,000 daily steps and add moderate exercise 3–4 times per week.")
    if row["lifestyle_score"] < 55:
        recs.append("Improve daily habits: increase fruit and vegetable intake, reduce sedentary hours, and structure exercise sessions.")
    if row["bio_age_gap"] > 3:
        recs.append("Your biological age trend is above your chronological age. Prioritize blood pressure, glucose control, recovery, and movement.")
    if row["stress_level"] >= 8:
        recs.append("Stress appears elevated. Add recovery rituals, reduce evening stimulation, and protect sleep duration.")
    if row["sbp_mmhg"] >= 140:
        recs.append("Blood pressure is elevated. A cardiovascular screening and regular monitoring would be a strong next step.")
    if row["hba1c_pct"] >= 6.5:
        recs.append("Glucose markers are elevated. Consider metabolic screening and nutrition-focused preventive care.")
    if row["steps_last7"] < 5000:
        recs.append("Recent movement is low. Start with small daily walking targets and gradually increase consistency.")
    if row["sleep_duration_last7"] < 6.5:
        recs.append("Recent sleep duration is short. Protecting sleep may improve recovery, resilience, and cardiometabolic health.")

    if not recs:
        recs.append("You are on a relatively strong path. Maintain your current habits and continue monitoring long-term trends.")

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
    priority_domain = min(
        {
            "Sleep & Recovery": row["sleep_score"],
            "Cardiovascular Fitness": row["cardio_score"],
            "Lifestyle & Behavioral": row["lifestyle_score"],
            "Biological Age Health": row["bio_age_health_score"],
        },
        key=lambda k: {
            "Sleep & Recovery": row["sleep_score"],
            "Cardiovascular Fitness": row["cardio_score"],
            "Lifestyle & Behavioral": row["lifestyle_score"],
            "Biological Age Health": row["bio_age_health_score"],
        }[k],
    )

    return f"""
Hello {row['patient_id']}. Here is your latest longevity snapshot.

Overall longevity score: {row['longevity_score']:.1f}
Overall risk level: {row['overall_risk_level']}
Biological age estimate: {row['biological_age_est']:.1f}
Chronological age: {row['age']}
Biological age gap: {row['bio_age_gap']:.1f}

Dimension scores:
- Sleep & Recovery: {row['sleep_score']:.1f}
- Cardiovascular Fitness: {row['cardio_score']:.1f}
- Lifestyle & Behavioral Risk: {row['lifestyle_score']:.1f}
- Biological Age Health: {row['bio_age_health_score']:.1f}

Key risk flags:
{row['risk_flags']}

Top priority:
Your lowest scoring area is {priority_domain}. Improving that area first is likely to create the fastest overall health gain.
""".strip()


def risk_color(risk_level: str) -> str:
    if risk_level == "Low":
        return "green"
    if risk_level == "Moderate":
        return "orange"
    return "red"


def main() -> None:
    st.title("AI Longevity Copilot")
    st.caption("Preventive, personalized care through an AI-driven longevity journey")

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

    top1, top2, top3, top4, top5 = st.columns(5)
    top1.metric("Longevity Score", f"{patient['longevity_score']:.1f}")
    top2.metric("Risk Level", patient["overall_risk_level"])
    top3.metric("Biological Age", f"{patient['biological_age_est']:.1f}")
    top4.metric("Actual Age", int(patient["age"]))
    top5.metric("Bio Age Gap", f"{patient['bio_age_gap']:.1f}")

    st.markdown("---")

    left, right = st.columns([1.1, 1])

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

        st.bar_chart(score_df.set_index("Dimension"))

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
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Risk Flags")
        color = risk_color(patient["overall_risk_level"])
        st.markdown(
            f"<div style='padding:10px;border-radius:10px;background-color:#f7f7f7;border-left:6px solid {color};'>"
            f"<b>{patient['overall_risk_level']} risk</b><br><br>{patient['risk_flags']}"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.subheader("AI Health Coach")
        st.text_area(
            "Coach Output",
            value=make_ai_coach_message(patient),
            height=250,
        )

        st.subheader("Recommended Actions")
        for rec in make_recommendations(patient):
            st.write(f"- {rec}")

        st.subheader("Relevant Preventive Offers")
        for offer in make_commercial_touchpoints(patient):
            st.write(f"- {offer}")

        st.subheader("Next Best Action")
        st.success(patient["next_best_action"])

    st.markdown("---")

    lower_left, lower_right = st.columns(2)

    with lower_left:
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
        st.dataframe(behavior_df, use_container_width=True, hide_index=True)

    with lower_right:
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
        st.dataframe(change_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Population Snapshot")
    dist1, dist2, dist3 = st.columns(3)
    dist1.metric("Patients", len(df))
    dist2.metric("High Risk", int((df["overall_risk_level"] == "High").sum()))
    dist3.metric("Moderate/Low Risk", int((df["overall_risk_level"] != "High").sum()))


if __name__ == "__main__":
    main()