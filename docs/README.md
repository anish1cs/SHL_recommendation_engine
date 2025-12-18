# SHL Assessment Recommendation Engine: Ethics, Data, and System Design

## Ethics & Compliance
- No PII or real candidate data is used; only public metadata and synthetic data.
- All scraping is limited to public SHL webpages, avoiding login-gated or confidential content.
- Synthetic data is generated to reflect realistic, non-identifiable hiring patterns.
- Model explainability is provided via SHAP, and fairness is considered in feature design and evaluation.
- The system is designed for transparency, auditability, and future integration with real SHL APIs.

## Data Sources
- **Assessment Metadata:** Scraped from https://www.shl.com/products/ and stored in `data/raw/shl_public_metadata.csv`.
- **Synthetic Hiring Data:** Generated in `data/synthetic/synthetic_hiring_events.csv` to simulate hiring outcomes.

## System Design
- **scraping/**: Scripts for public metadata extraction.
- **data/**: Raw and synthetic data storage.
- **features/**: Feature engineering pipeline for model-ready data.
- **models/**: ML model training, evaluation, and explainability (Random Forest, SHAP, etc.).
- **recommend/**: Ranking logic for assessment recommendations.
- **api/**: FastAPI service exposing `/recommend` endpoint.
- **docs/**: Documentation on ethics, data, and system design.

## ML & API
- Learning-to-rank approach using job and assessment features.
- Model outputs confidence scores and explanations for recommendations.
- API input/output strictly follows the project prompt for enterprise readiness.

## Fairness & Bias
- Synthetic data generation is designed to avoid bias and reflect realistic, ethical hiring patterns.
- Feature importance and model outputs are monitored for fairness.

## Explainability
- SHAP values are used to provide feature-level explanations for recommendations.

## Usage
- Run the FastAPI service and POST to `/recommend` with job/competency details to receive recommendations.

---

For further details, see code comments and each module's README.
