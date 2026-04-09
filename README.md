# AI Longevity Copilot

AI-powered preventive health MVP built during a hackathon.

Combines EHR, wearable, and lifestyle data to generate:
- Longevity score
- Biological age estimate
- Risk insights
- Personalized next best actions

---

## Problem

Healthcare data is fragmented across systems.  
This leads to reactive care instead of proactive prevention.

---

## Solution

AI Longevity Copilot unifies:

- EHR (clinical data)
- Wearable telemetry (90-day signals)
- Lifestyle survey data

It transforms them into:

- Longevity score
- Biological age estimate
- Risk level
- Risk flags
- Personalized recommendations
- Next best action

---

## Demo

Run locally:

streamlit run app.py

Then open:

http://localhost:8501

---

## Pipeline

1. Inspect data  
python src/data/inspect_data.py

2. Build features  
python src/features/build_patient_features.py

3. Run app  
streamlit run app.py

---

## Core Logic

- Aggregates wearable signals into patient-level features  
- Combines clinical + lifestyle data  
- Computes 4 dimensions:
  - Sleep & Recovery
  - Cardiovascular Fitness
  - Lifestyle Behavior
  - Biological Age Health  

- Produces:
  - Longevity score
  - Risk classification
  - Actionable insights  

---

## Tech Stack

- Python
- Pandas
- Streamlit
- Scikit-learn
- Matplotlib

---

## Disclaimer

This is a hackathon MVP and not a medical device.

---

## Author

Mukul  
University of Bremen
