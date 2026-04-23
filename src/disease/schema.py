"""
Pydantic v2 input schema for the prediction API.

Field constraints are derived from the UCI Heart Disease clinical documentation
and standard physiological ranges.  Strict validation ensures the model never
receives out-of-distribution inputs silently — it surfaces a clear 422 error
instead, enabling the caller to fix upstream data issues.

Field reference
---------------
age         : Age in years
sex         : 1 = male, 0 = female
cp          : Chest pain type — 0: typical angina, 1: atypical angina,
              2: non-anginal pain, 3: asymptomatic
trestbps    : Resting blood pressure (mm Hg) on admission
chol        : Serum cholesterol (mg/dl)
fbs         : Fasting blood sugar > 120 mg/dl  (1 = true, 0 = false)
restecg     : Resting ECG results — 0: normal, 1: ST-T wave abnormality,
              2: left ventricular hypertrophy
thalach     : Maximum heart rate achieved
exang       : Exercise-induced angina  (1 = yes, 0 = no)
oldpeak     : ST depression induced by exercise relative to rest
slope       : Slope of peak exercise ST segment — 0: upsloping, 1: flat,
              2: downsloping
ca          : Number of major vessels (0–3) coloured by fluoroscopy
thal        : Thalassemia — 1: normal, 2: fixed defect, 3: reversible defect
"""

from typing import Literal

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    """
    Validated input schema for the /predict endpoint.

    All fields are required.  Unknown fields are rejected (extra="forbid").
    422 Unprocessable Entity is returned with field-level error messages
    for any constraint violation.
    """

    model_config = {"extra": "forbid"}

    # Demographic
    age: int = Field(..., ge=18, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="Sex (1=male, 0=female)")

    # Symptoms
    cp: Literal[0, 1, 2, 3] = Field(..., description="Chest pain type (0–3)")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina (1=yes)")

    # Vitals
    trestbps: int = Field(..., ge=80, le=220,
                           description="Resting blood pressure (mm Hg)")
    thalach: int = Field(..., ge=60, le=220,
                          description="Maximum heart rate achieved")
    oldpeak: float = Field(..., ge=0.0, le=10.0,
                            description="ST depression (exercise vs rest)")

    # Labs
    chol: int = Field(..., ge=100, le=600,
                       description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl")

    # Diagnostics
    restecg: Literal[0, 1, 2] = Field(..., description="Resting ECG result (0–2)")
    slope: Literal[0, 1, 2] = Field(..., description="Slope of peak exercise ST (0–2)")
    ca: Literal[0, 1, 2, 3, 4] = Field(...,
                                         description="Major vessels coloured by fluoroscopy (0–4)")
    thal: Literal[1, 2, 3] = Field(..., description="Thalassemia type (1=normal, 2=fixed, 3=reversible)")


class PredictionResponse(BaseModel):
    """Response schema returned by POST /predict."""
    probability: float = Field(..., description="Calibrated probability of heart disease")
    prediction: int = Field(..., description="Binary prediction (1=disease, 0=no disease)")
    risk_level: str = Field(..., description="Human-readable risk category")
    model_version: str
    calibration_method: str
    disclaimer: str = (
        "This output is for research and demonstration purposes only. "
        "It is NOT intended for clinical decision-making."
    )


def probability_to_risk_level(prob: float) -> str:
    """Convert a probability to a human-readable risk category."""
    if prob < 0.30:
        return "Low"
    elif prob < 0.60:
        return "Moderate"
    else:
        return "High"
