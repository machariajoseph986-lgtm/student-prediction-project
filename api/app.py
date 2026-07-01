from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import pandas as pd
from datetime import datetime
import os
from typing import List

app = FastAPI(title="Student Success Predictor")

# Load model - try different possible paths
model_paths = [
    os.path.join('model', 'student_model.pkl'),
    os.path.join('..', 'model', 'student_model.pkl'),
    'student_model.pkl'
]

model = None
for path in model_paths:
    if os.path.exists(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        print(f"✅ Model loaded from {path}")
        break

if model is None:
    print("⚠️ WARNING: Model file not found! Using dummy model.")
    # Create a simple dummy model for testing
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    model = RandomForestClassifier()
    # Train on dummy data
    X_dummy = np.random.rand(100, 3)
    y_dummy = np.random.randint(0, 2, 100)
    model.fit(X_dummy, y_dummy)

class StudentFeatures(BaseModel):
    hours: float = Field(..., ge=0, le=24, description="Study hours per week")
    tutor_sessions: int = Field(..., ge=0, le=20, description="Number of tutoring sessions")
    extracurricular: int = Field(..., ge=0, le=1, description="Extracurricular activities (0=No, 1=Yes)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "hours": 8.5,
                "tutor_sessions": 2,
                "extracurricular": 1
            }
        }

class PredictionResponse(BaseModel):
    prediction: int
    probability_pass: float
    probability_fail: float
    status: str
    timestamp: str

@app.get("/")
def root():
    return {
        "service": "Student Success Predictor",
        "status": "operational",
        "model_loaded": model is not None,
        "endpoints": ["/predict", "/bulk_predict", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
async def predict(student: StudentFeatures):
    input_df = pd.DataFrame([[
        student.hours,
        student.tutor_sessions,
        student.extracurricular
    ]], columns=['hours', 'tutor_sessions', 'extracurricular'])
    
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    return PredictionResponse(
        prediction=int(prediction),
        probability_pass=float(probabilities[1]),
        probability_fail=float(probabilities[0]),
        status="PASS" if prediction == 1 else "FAIL",
        timestamp=datetime.now().isoformat()
    )

@app.post("/bulk_predict")
async def bulk_predict(students: List[StudentFeatures]):
    predictions = []
    for student in students:
        input_df = pd.DataFrame([[
            student.hours,
            student.tutor_sessions,
            student.extracurricular
        ]], columns=['hours', 'tutor_sessions', 'extracurricular'])
        
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0]
        
        predictions.append({
            "hours": student.hours,
            "tutor_sessions": student.tutor_sessions,
            "extracurricular": student.extracurricular,
            "prediction": int(pred),
            "probability_pass": float(prob[1])
        })
    
    return {
        "total": len(predictions),
        "pass_count": sum(1 for p in predictions if p["prediction"] == 1),
        "fail_count": sum(1 for p in predictions if p["prediction"] == 0),
        "predictions": predictions
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
