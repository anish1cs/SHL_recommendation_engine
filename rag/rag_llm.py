import os
from dotenv import load_dotenv
load_dotenv()
from typing import List, Dict
from rag.retriever import retrieve_catalog
# For OpenAI API

import requests

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-groq-api-key")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

LLM_SYSTEM_PROMPT = """
You are an AI assistant recommending SHL assessments for hiring. 
Given the following job details and relevant product catalog entries, suggest the best assessments and explain your reasoning.
Respond in the specified JSON format.
"""

LLM_USER_PROMPT = """
Job Details:
{job_details}

Relevant Catalog Entries:
{catalog_chunks}

Respond with a JSON object:
{{
  "recommendations": [
    {{
      "assessment_name": "...",
      "confidence": ...,
      "reason": ["...", "..."]
    }}
  ]
}}
"""

def generate_recommendation(job_details: Dict, top_k: int = 5) -> Dict:
    # 1. Retrieve relevant catalog entries
    query = f"{job_details['job_title']}, {job_details['job_level']}, {job_details['hiring_stage']}, {', '.join(job_details['required_competencies'])}, {job_details['industry']}"
    retrieved = retrieve_catalog(query, top_k=top_k)
    catalog_chunks = "\n---\n".join([chunk for chunk, _ in retrieved])
    # 2. Compose prompt
    prompt = LLM_USER_PROMPT.format(job_details=job_details, catalog_chunks=catalog_chunks)
    # 3. Call Groq API
    headers = {
      "Authorization": f"Bearer {GROQ_API_KEY}",
      "Content-Type": "application/json"
    }
    payload = {
      "model": "llama-3.1-8b-instant",  # Updated to supported Groq model
      "messages": [
        {"role": "system", "content": LLM_SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
      ],
      "temperature": 0.2,
      "max_tokens": 512
    }
    response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    try:
      content = response.json()["choices"][0]["message"]["content"]
      import json as pyjson
      # Try to extract JSON from code block or text
      import re
      match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
      if match:
        json_str = match.group(1)
      else:
        # Fallback: try to find first curly brace block
        match = re.search(r'({[\s\S]+})', content)
        json_str = match.group(1) if match else content
      return pyjson.loads(json_str)
    except Exception as e:
      return {"error": str(e), "raw": response.text}

if __name__ == "__main__":
    job_details = {
        "job_title": "Graduate Analyst",
        "job_level": "Graduate",
        "hiring_stage": "Screening",
        "required_competencies": ["Numerical Reasoning", "Problem Solving"],
        "industry": "Technology"
    }
    result = generate_recommendation(job_details)
    print(result)
