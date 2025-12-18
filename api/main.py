from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import uvicorn
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from recommend.recommend_engine import recommend_assessments

app = FastAPI()

class RecommendRequest(BaseModel):
    job_title: str
    job_level: str
    hiring_stage: str
    required_competencies: List[str]
    industry: str

class Recommendation(BaseModel):
    assessment_name: str
    confidence: float
    reason: List[str]

class RecommendResponse(BaseModel):
    recommendations: List[Recommendation]

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    result = recommend_assessments(
        req.job_title,
        req.job_level,
        req.hiring_stage,
        req.required_competencies,
        req.industry
    )
    return result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
