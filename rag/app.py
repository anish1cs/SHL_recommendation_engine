
import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from rag.rag_llm import generate_recommendation

st.set_page_config(page_title="SHL GenAI Assessment Recommender", layout="centered")
st.title("SHL GenAI Assessment Recommendation Engine")

with st.form("recommend_form"):
    job_title = st.text_input("Job Title", "Graduate Analyst")
    job_level = st.selectbox("Job Level", ["Graduate", "Entry", "Professional", "Technical", "Managerial", "Executive"])
    hiring_stage = st.selectbox("Hiring Stage", ["Screening", "Interview", "Final", "Other"])
    required_competencies = st.text_input("Required Competencies (comma-separated)", "Numerical Reasoning, Problem Solving")
    industry = st.text_input("Industry", "Technology")
    submitted = st.form_submit_button("Get Recommendations")

if submitted:
    with st.spinner("Generating recommendations..."):
        job_details = {
            "job_title": job_title,
            "job_level": job_level,
            "hiring_stage": hiring_stage,
            "required_competencies": [c.strip() for c in required_competencies.split(",")],
            "industry": industry
        }
        result = generate_recommendation(job_details)
    if "recommendations" in result:
        st.success("Recommendations:")
        for rec in result["recommendations"]:
            st.markdown(f"**{rec['assessment_name']}** (Confidence: {rec['confidence']})")
            st.markdown("- " + "\n- ".join(rec["reason"]))
            st.markdown("---")
    else:
        st.error(f"Error: {result.get('error', 'Unknown error')}")
        st.text(result.get('raw', ''))
