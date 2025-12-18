
# SHL GenAI Assessment Recommendation Engine (RAG)

## Brief Project Description
This project is a full-stack, explainable, and ethical AI/ML system for recommending SHL assessments for hiring. It uses a Retrieval-Augmented Generation (RAG) approach, combining public SHL product metadata, synthetic hiring data, semantic retrieval, and a large language model (LLM) to provide tailored, auditable recommendations for any job role and hiring stage. The system is designed for enterprise use, with a Streamlit web UI, modular backend, and full compliance documentation.

---

## Project Directory Structure
```
shl_recommendation/
│   .env                  # API keys and secrets (not tracked)
│   .gitignore            # Ignore rules for git
│   README.md             # Project documentation
│   requirements.txt      # Python dependencies
│
├── api/                  # (Optional) FastAPI service for future API endpoints
├── data/                 # Data storage
│   ├── raw/              # Public SHL metadata (CSV)
│   └── synthetic/        # Synthetic hiring data and scripts
├── docs/                 # Ethics, compliance, and system documentation
├── features/             # Feature engineering pipeline
├── models/               # ML model training, evaluation, and SHAP explainability
├── rag/                  # RAG pipeline (embedding, retrieval, LLM, Streamlit UI)
├── recommend/            # (Legacy) Classic ML recommendation logic
├── scraping/             # Scripts to extract public SHL metadata
└── .venv/                # Python virtual environment (not tracked)
```

---

## Recent Changes
- Switched LLM integration to use Groq's `llama-3.1-8b-instant` model for RAG generation.
- Improved JSON parsing from LLM responses for robust recommendations.
- Added .env and .gitignore for secure and clean project management.
- Updated README with directory structure and compliance notes.


## Overview
This project is an enterprise-ready, ethical, and explainable AI/ML system for recommending SHL assessments for hiring, using a Retrieval-Augmented Generation (RAG) approach. It combines public SHL product metadata, synthetic hiring data, semantic retrieval, and a large language model (LLM) to provide tailored assessment recommendations for any job role and hiring stage.

---

## Features
- **Public Data Only:** Ingests only public SHL assessment metadata (no PII, no candidate data).
- **Synthetic Data:** Generates realistic synthetic hiring outcomes for model training.
- **Feature Engineering:** Computes competency overlap, suitability, historical success, and more.
- **ML Modeling:** Trains a learning-to-rank model (Random Forest, SHAP explainability) for baseline recommendations.
- **RAG Pipeline:** Uses semantic search (Sentence Transformers) and a Groq LLM (e.g., llama-3.1-8b-instant) to generate recommendations grounded in the SHL product catalog.
- **Web UI:** Streamlit app for user-friendly, auditable recommendations.
- **API Ready:** Modular design for future FastAPI endpoints.
- **Compliance:** Fully documented, auditable, and explainable.

---

## Architecture
```
User Input (job, stage, competencies)
        │
   [Streamlit Web UI]
        │
   [RAG Pipeline]
   ┌─────────────┬─────────────────────────────┐
   │             │                             │
Retriever   (Semantic Search)           Generator (LLM)
   │             │                             │
[Product Catalog]                 [Groq LLM: llama-3.1-8b-instant]
   │             │                             │
   └─────────────┴─────────────────────────────┘
        │
  Recommendations + Explanations
```

---

## Key Components
- **scraping/**: Scripts to extract public SHL metadata.
- **data/**: Raw and synthetic data storage.
- **features/**: Feature engineering pipeline.
- **models/**: ML model training, evaluation, and SHAP explainability.
- **rag/**: RAG pipeline (embedding, retrieval, LLM integration, Streamlit UI).
- **api/**: (Optional) FastAPI service for future API endpoints.
- **docs/**: Ethics, compliance, and system documentation.

---

## How It Works
1. **Data Collection:** Scrapes public SHL product metadata and generates synthetic hiring data.
2. **Feature Engineering:** Computes features for learning-to-rank modeling.
3. **Model Training:** Trains a Random Forest model and provides SHAP-based explainability.
4. **RAG Pipeline:**
   - Embeds product catalog using Sentence Transformers.
   - Retrieves relevant catalog entries for a user query.
   - Sends context and user input to a Groq LLM (llama-3.1-8b-instant) for grounded, explainable recommendations.
5. **Web UI:** Users enter job details and receive recommendations with confidence scores, explanations, and source catalog entries.

---

## Example Input/Output
**Input:**
```
{
  "job_title": "Graduate Analyst",
  "job_level": "Graduate",
  "hiring_stage": "Screening",
  "required_competencies": ["Numerical Reasoning", "Problem Solving"],
  "industry": "Technology"
}
```

**Output:**
```
{
  "recommendations": [
    {
      "assessment_name": "Verify Numerical Reasoning",
      "confidence": 0.92,
      "reason": [
        "Strong historical success for graduate screening",
        "High competency overlap",
        "Low candidate drop-off rate"
      ]
    }
  ]
}
```

---

## Compliance & Ethics
- **No PII:** Only public metadata and synthetic data are used.
- **Explainability:** SHAP values and LLM explanations are provided.
- **Auditability:** All recommendations are traceable to catalog sources.
- **Fairness:** Synthetic data is designed to avoid bias.
- **Documentation:** See docs/ for full compliance details.

---

## Setup & Usage
1. Clone the repo and create a Python virtual environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Add your Groq API key to a `.env` file:
   ```
   GROQ_API_KEY=your-groq-api-key
   ```
4. Run the Streamlit app:
   ```
   streamlit run rag/app.py
   ```
5. Enter job details in the web UI and get recommendations!

---

## Extensibility
- Swap in new LLMs or retrievers as needed.
- Add more features, evaluation metrics, or API endpoints.
- Integrate with real SHL APIs in the future.

---
![sample output](imge/o2.png)
![sample output](imge/o1.png)


## License & Attribution
- For demo/educational use only. Not affiliated with SHL.
- Uses open-source libraries and public SHL product information.

---

For more details, see the docs/ directory and code comments throughout the project.
