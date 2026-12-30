# PakRetail Intelligence OS

**Bilingual (English & Roman Urdu) AI Business Intelligence & Multi-Agent System for Pakistani Retail**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-C2410C?style=for-the-badge&logo=streamlit&logoColor=white)](https://palwashamushtaq123-pakretail-intelligence-os-app-jjkhvc.streamlit.app/) [![CI Pipeline](https://img.shields.io/badge/GitHub%20Actions-Passing-0F766E?style=for-the-badge&logo=githubactions&logoColor=white)](#cicd-pipeline) [![Python](https://img.shields.io/badge/Python-3.11-1C1917?style=for-the-badge&logo=python&logoColor=white)](#tech-stack) [![Docker](https://img.shields.io/badge/Docker-Ready-0284C7?style=for-the-badge&logo=docker&logoColor=white)](#run-with-docker)

> **Live App:** <https://palwashamushtaq123-pakretail-intelligence-os-app-jjkhvc.streamlit.app/>

---

## 1. The Problem

A multi-city retail company operating across five Pakistani cities (**Karachi, Lahore, Islamabad, Multan, and Peshawar**) handles thousands of orders, customer reviews, and policy documents. Management faced four real-world challenges:

1. **Unreliable Sales Numbers:** Raw order data (`5,015` rows) contained duplicate records (`15` duplicates) plus **Returned** and **Cancelled** orders that could inflate revenue if not cleaned properly.
2. **Unlabeled Customer Feedback:** `1,200` customer reviews had no category tags, making it hard to spot which products had the highest defect complaints or delivery issues.
3. **Slow Policy Lookups:** Support and management teams had to manually search through six policy and catalog documents to answer refund, warranty, return, and delivery SLA questions.
4. **Disconnected Insights:** Numbers, customer complaints, and company policies lived in separate files instead of working together to give clear business recommendations.

---

## 2. The Solution

**PakRetail Intelligence OS** brings everything together in one fast, production-style Streamlit dashboard powered by **data analytics**, **few-shot AI review classification**, **grounded policy RAG**, and a **5-agent AI system**:

* **Task 1 — Data Analysis & Classification:** Automatically cleans duplicate orders, calculates **completed-order revenue after discounts** in PKR, tracks **revenue leakage** from cancelled/returned orders, visualizes city/channel/monthly trends, and classifies all `1,200` reviews into 5 exact categories with a downloadable **`predictions.csv`** (`review_id, predicted_label`).
* **Task 2 — Policy RAG Engine:** Loads and chunks all 6 company policy documents (`docs/*.txt`), runs fast **TF-IDF + cosine similarity retrieval**, answers questions strictly from retrieved excerpts with **exact filename citations**, and safely reports when information is insufficient.
* **Task 3 — Multi-Agent AI System:** Coordinates a **Manager Agent** that delegates tasks to the **Data Analyst**, **Classification**, **Knowledge (RAG)**, and **Recommendation** agents—showing a transparent **Agent Handoff Trace** so users can see how every answer was built.

---

## 3. What Makes This Project Unique

Most hackathon projects look like generic dashboards with a single chat box. **PakRetail Intelligence OS** was built to stand out:

* **Bilingual Mode (English & Roman Urdu):** A one-click `English | Roman Urdu` toggle lets Pakistani teams get policy answers and executive recommendations in clear, natural Roman Urdu while keeping exact PKR values and policy citations.
* **Completed Revenue vs. Leakage Radar:** Separates **Completed Revenue (`PKR 96,508,360`)** from **Cancelled/Returned Leakage (`PKR 10,918,830`)** so leadership sees the real financial picture immediately.
* **Instant Policy Eligibility Checker:** An interactive SLA, Return & Warranty simulator (no LLM call required) that checks whether a customer qualifies for a replacement, repair, or return based on city, product, days since delivery, and condition.
* **Resilient Multi-Key & Model Failover:** Built-in failover across two Gemini API keys and fallback models (`gemini-3.6-flash` → `gemini-3.5-flash-lite` → `gemini-2.5-flash`), plus grounded offline fallbacks so the app never crashes during a live demo even if a free-tier quota limit is hit.
* **Distinct Editorial UI:** Custom CSS (`style/theme.css`) and reusable HTML templates (`templates/`) with a warm parchment, terracotta (`#C2410C`), and jade (`#0F766E`) palette—clean, readable, and memorable.
* **Production DevOps:** Includes a passing **GitHub Actions CI/CD workflow** (`.github/workflows/ci-cd.yml`) and a ready-to-run **Dockerfile** + **docker-compose.yml**.

---

## 4. Key Outcomes & Dashboard Screenshots

### Main Dashboard & Sales Analytics

Shows cleaned KPIs (**Completed Revenue: PKR 96,508,360**, **Leakage: PKR 10,918,830**, **Top City: Karachi**, **1,200 Reviews Queue**), top 5 products (**Cooler**, **Air Fryer**, **Headphones**, **Fan**, **Webcam**), and monthly completed revenue trends.

![Main Dashboard](assets/dashboard_1.png)

### City-Wise Sales, Channels, Review Categories & Defect Rates

Compares revenue across all 5 cities, Online vs. Store split (**50.1% Online / 49.9% Store**), order statuses, 5-category review breakdown, and defect complaint rate by product (**Earbuds** highest).

![Analytics Breakdown](assets/dashboard_2.png)

### Classified Reviews Output (`predictions.csv`)

All `1,200` customer reviews classified using `example.csv` few-shot grounding into `Delivery`, `Product Defect`, `Billing`, `Order Fulfillment`, and `Positive Feedback`, ready for one-click CSV export.

![Predictions Table](assets/dashbaord_3.PNG)

### Policy RAG with Source Citations (Roman Urdu Mode)

Retrieves exact policy rules from `Warranty_Policy.txt`, `Return_Policy.txt`, and other company documents with transparent citations and graceful handling of API quota limits.

![Policy RAG Response](assets/response_1.png)

### Multi-Agent System — Executive Recommendations (English)

Full executive summary with prioritized business recommendations and expandable **Agent Handoff Trace**.

![Multi-Agent English Response](assets/response_2.png)

### Multi-Agent System — Executive Recommendations (Roman Urdu)

Same data-grounded intelligence delivered directly in natural Roman Urdu for local teams.

![Multi-Agent Roman Urdu Response](assets/response_3.png)

### GitHub Actions CI/CD Pipeline

Automated workflow validating Python syntax, required dataset/policy files, and core module imports on every push to `main`.

![CI/CD Workflow Passing](assets/Screenshot%202026-12-30%20at%2020-37-35%20All%20workflows.png)

---

## 5. System Architecture

```text
data/*.csv (orders, products, reviews, example) ──► modules/analytics.py ──┐
                                                                           ├──► Manager Agent ──► Recommendation Agent
docs/*.txt (6 Company Policy Documents) ─────────► modules/rag_engine.py ──┘        │
                                                                                    ▼
                                                                      Transparent Handoff Trace
                                                                      (English / Roman Urdu UI)
```

---

## 6. Project Structure

```text
pakretail-intelligence-os/
├── .github/
│   └── workflows/
│       └── ci-cd.yml          # Automated CI pipeline (syntax, files, smoke test)
├── .streamlit/
│   └── config.toml            # Editorial Streamlit theme configuration
├── assets/                    # Outcome & CI/CD screenshots used in this README
├── config/
│   └── llm_client.py          # Dual-key Gemini client with model & quota failover
├── data/
│   ├── example.csv            # 10 labeled few-shot classification examples
│   ├── orders.csv             # 5,015 order records (incl. 15 duplicates)
│   ├── products.csv           # 12 products across 4 categories (PKR prices)
│   └── reviews.csv            # 1,200 unlabeled customer reviews
├── docs/
│   ├── Billing_Policy.txt
│   ├── Delivery_Policy.txt
│   ├── Order_Fulfillment.txt
│   ├── Product_Catalog.txt
│   ├── Return_Policy.txt
│   └── Warranty_Policy.txt
├── modules/
│   ├── agents.py              # Manager, Analyst, Classifier, Knowledge & Recommendation agents
│   ├── analytics.py           # Data cleaning, revenue/leakage KPIs, charts & review classifier
│   └── rag_engine.py          # Document chunking, TF-IDF vector search & cited answers
├── style/
│   └── theme.css              # Custom editorial CSS styling
├── templates/
│   ├── header.html            # Reusable hero header template
│   └── kpi_card.html          # Reusable KPI card template
├── .dockerignore
├── .env.example
├── .gitignore
├── app.py                     # Main Streamlit application
├── docker-compose.yml
├── Dockerfile
├── readme.txt                 # Original hackathon specification
└── requirements.txt
```

---

## 7. Tech Stack

* **Frontend / App:** Streamlit, Custom CSS, HTML Templates, Plotly
* **Data & ML:** Pandas, NumPy, Scikit-learn (TF-IDF Vectorizer & Cosine Similarity)
* **LLM & Agents:** Google Gemini API (`google-genai`), dual-key failover, custom multi-agent orchestrator
* **DevOps:** Docker, Docker Compose, GitHub Actions CI/CD, Streamlit Community Cloud

---

## 8. How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/palwashamushtaq123/pakretail-intelligence-os.git
cd pakretail-intelligence-os

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables (.env)
GOOGLE_API_KEY_1=your_first_gemini_api_key
GOOGLE_API_KEY_2=your_second_gemini_api_key
GEMINI_MODEL=gemini-3.6-flash

# 5. Launch the app
streamlit run app.py
```

---

## 9. Run with Docker

```bash
# Using Docker Compose
docker compose up --build -d

# Or using Docker CLI
docker build -t pakretail-intelligence-os .
docker run -d --name pakretail-bi -p 8501:8501 --env-file .env pakretail-intelligence-os
```

Open `http://localhost:8501` in your browser.

---

## 10. CI/CD Pipeline

Every push and pull request to `main` triggers **`.github/workflows/ci-cd.yml`**, which automatically:

1. Installs all dependencies from `requirements.txt`.
2. Runs `python -m compileall app.py config modules` for syntax checks.
3. Verifies that all required CSV datasets and policy `.txt` files exist.
4. Executes a smoke test to confirm core module imports and RAG chunk loading.

---

## 11. Author

**Palwasha Mushtaq**\
Live Demo: [PakRetail Intelligence OS on Streamlit](https://palwashamushtaq123-pakretail-intelligence-os-app-jjkhvc.streamlit.app/)