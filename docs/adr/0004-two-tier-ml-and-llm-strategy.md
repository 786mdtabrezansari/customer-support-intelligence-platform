# ADR 0004: Multi-Model Machine Learning Evaluation & Simple LLM Summarizer

## Status

Status: **Accepted**

## Context

The platform requires:

1. **Automated Classification:** Predicting Ticket Category, Priority, Sentiment, and Department routing from raw text.
2. **Model Selection Protocol:** Rather than arbitrarily picking a single machine learning model, industry best practice mandates systematically training and benchmarking multiple candidate algorithms against standardized evaluation metrics before selecting the production model.
3. **Generative Assistance:** Generating a concise 2-sentence summary of customer complaints and drafting an empathetic response for human support agent review.

We evaluated candidate classification algorithms and LLM integration patterns:

- **ML Candidates:** Logistic Regression, Multinomial Naive Bayes, Linear Support Vector Classifier (LinearSVC), and Random Forest.
- **LLM Integration:** Direct single-call LLM vs. complex autonomous multi-agent frameworks (e.g., LangGraph, CrewAI, AutoGen).

## Decision

1. **Multi-Model Evaluation & Selection Pipeline:**
   We implement a systematic evaluation harness that trains **Logistic Regression**, **Multinomial Naive Bayes**, **LinearSVC**, and **Random Forest** on TF-IDF text features.
   Every model is evaluated across five standard metrics:
   - **Accuracy**
   - **Precision** (Macro & Weighted)
   - **Recall** (Macro & Weighted)
   - **F1-Score** (Macro & Weighted)
   - **Confusion Matrix**
   The model achieving the highest F1-Macro score is automatically selected and serialized using `joblib` for real-time serving. The benchmark comparison and confusion matrices are persisted and surfaced in the Streamlit UI.

2. **Simple Single-Call LLM (No Autonomous Agent Loops):**
   We implement a direct, single-function LLM call dedicated strictly to:
   - Producing an executive **2-sentence summary** of the customer's issue.
   - Drafting an empathetic **suggested response**.
   We explicitly reject autonomous multi-agent frameworks to ensure deterministic latency, low token costs, and simple maintainability.

## Consequences

### Positive

- Demonstrates rigorous Data Science & Machine Learning engineering practices on your resume (benchmarking algorithms, computing confusion matrices, and selecting models based on empirical metrics).
- Sub-15ms classification latency with zero external API costs for routing.
- High agent productivity through automated summaries without unpredictable multi-agent behavior.
- Clean, interview-defensible code structure with zero unnecessary bloat.

### Negative

- Multi-model training script takes slightly longer to run during the initial training phase (around 5–15 seconds on CPU) as it trains and benchmarks 4 algorithms.
- Model performance depends on the quality and balance of the initial support ticket dataset.

## Implementation Alignment

- **Sentiment Analysis Excluded:** Although the original Context above mentioned Sentiment prediction, sentiment analysis was **excluded from the final implemented scope** across ML training (`src/ml/train.py`), inference (`src/services/prediction_service.py`), routing (`src/services/routing_service.py`), database tables (`tickets`, `model_evaluations`), API schemas, and Streamlit UI.
- **Active ML Tasks & Models:** Two independent classification targets are trained and served:
  1. **Category Classification (6 classes):** `PAYMENT`, `REFUND`, `DELIVERY`, `CANCELLATION`, `ACCOUNT`, `TECHNICAL`.
  2. **Priority Classification (4 classes):** `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.
  - All 4 candidate models are benchmarked via 5-fold Stratified CV (Macro-F1 selection) on an 80/20 stratified split in `src/ml/train.py`: `LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC` (`LinearSVC` wrapped in `CalibratedClassifierCV`), and `RandomForest`. Benchmark results and confusion matrices are persisted to `model_evaluations` via `src/database/seed.py`.
- **Persisted ML Artifacts (`saved_models/`):**
  - `saved_models/tfidf_vectorizer.joblib` (`TfidfVectorizer`, n-gram `(1, 2)`, `max_features=5000`, `sublinear_tf=True`)
  - `saved_models/category_model.joblib`
  - `saved_models/priority_model.joblib`
  - `saved_models/model_metadata.json`
- **Two-Gate Confidence Thresholds & Fallbacks (`0.65`):** `PredictionService` + `routing_service.py` enforce independent confidence gates (`CONFIDENCE_THRESHOLD = 0.65`):
  - If `category_confidence < 0.65` (or missing), `assign_department()` falls back to **`TECHNICAL`** (`Department.TECHNICAL`).
  - If `priority_confidence < 0.65` (or missing) and no Supervisor override is provided, `assign_priority()` falls back to **`MEDIUM`** (`TicketPriority.MEDIUM`).
  - If either confidence score falls below `0.65`, `requires_human_review` is set to `True`.
- **Single-Call SLA-Aware LLM & HITL Workflow:** `LLMService` (`src/services/llm_service.py`, exposed via `POST /api/v1/tickets/{ticket_identifier}/summarize`) makes a single JSON-mode OpenAI chat-completions call (`OPENAI_MODEL`, default `gpt-4o-mini`) or falls back deterministically to `template-fallback` when `OPENAI_API_KEY` is blank/unavailable, with DB caching (`source="cached"`, `model_used="cached-draft"`). In `src/ui/components/agent_workbench.py`, AI-generated drafts are strictly human-in-the-loop: agents must explicitly review/edit and click to send replies, and manually edited drafts are protected from silent overwrite.
