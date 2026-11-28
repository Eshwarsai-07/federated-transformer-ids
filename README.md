# Federated Transformer IDS

Risk-Aware Federated Transformer Intrusion Detection System with Explainable AI (SHAP) and Local Cybersecurity Knowledge-Base Retrieval-Augmented Generation (RAG).

---

## 1. Repository Architecture

The project is structured into distinct, modular backend and frontend workspaces:

```text
federated-transformer-ids/
│
├── backend/
│   ├── api/                               # FastAPI endpoints, auth, schemas, and services
│   │   ├── app.py                         # Application routing & centralized exception handlers
│   │   ├── auth.py                        # Argon2id password hashing & JWT token verification
│   │   ├── database.py                    # SQLAlchemy SQLite configuration & User/Incident models
│   │   ├── schemas.py                     # Pydantic request/response schemas
│   │   ├── model.py                       # Dual-Head FT-Transformer PyTorch architecture
│   │   ├── explainer.py                   # KernelSHAP explainability service
│   │   ├── security_analyzer.py           # RAG cybersecurity incident analysis (Groq LLM)
│   │   ├── report_generator.py            # ReportLab PDF security report generation
│   │   └── csv_validator.py               # 41-feature NSL-KDD CSV validation & parser
│   ├── checkpoints/                       # Trained PyTorch weights, risk engine configs
│   ├── data/
│   │   ├── indexing/                      # Chunking, embedding generation & FAISS store
│   │   ├── ingestion/                     # MITRE ATT&CK, CISA KEV, NIST SP 800-61 parsers
│   │   ├── knowledge_base/                # Processed canonical documents & FAISS index
│   │   ├── retrieval/                     # Security knowledge vector retriever
│   │   └── users.db                       # Local SQLite user & incident database
│   ├── datasets/                          # Benchmark traffic datasets (NSL-KDD, BoT-IoT)
│   ├── processed_data/                    # Preprocessor pipeline, SHAP background sample
│   ├── results/                           # Evaluation metrics, visualizations, and ablation data
│   ├── scratch/                           # Diagnostic and stage validation scripts
│   ├── requirements.txt                   # Backend Python dependencies
│   ├── .env.example                       # Backend environment template
│   └── .env                               # Local backend secrets (git-ignored)
│
├── frontend/                              # React + Vite + Tailwind CSS (Separate development)
│
├── docs/                                  # Project documentation and research papers
├── README.md                              # This documentation file
└── .gitignore                             # Repository git ignore configuration
```

> **Note on Frontend:** The `frontend/` directory contains the React, Vite, and Tailwind CSS user interface and is maintained independently. All commands below are for backend setup and operations.

---

## 2. Backend Setup & Installation

### Prerequisites
- Python 3.11+
- Git

### 1. Create and Activate a Virtual Environment
From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
Install all backend packages from `backend/requirements.txt`:

```powershell
pip install -r backend/requirements.txt
```

### 3. Configure Environment Variables
Copy the environment template in `backend/` to `.env`:

```powershell
Copy-Item backend/.env.example backend/.env
```

Edit `backend/.env` with your desired configuration:
- `GROQ_API_KEY`: API key for Groq Cloud LLM (for RAG security analysis).
- `GROQ_MODEL`: Default `llama-3.3-70b-versatile`.
- `JWT_SECRET_KEY`: A secure 64-character secret key for JWT signing.
- `JWT_ALGORITHM`: Default `HS256`.
- `ACCESS_TOKEN_EXPIRE_MINUTES`: JWT token validity in minutes (default `60`).
- `DATABASE_URL`: SQLite URL (default `sqlite:///./data/users.db`).
- `MAX_CSV_UPLOAD_MB`: Maximum permitted CSV upload size (default `25`).

---

## 3. Starting the Backend Server

You can start the FastAPI application directly from the **repository root** without modifying your working directory:

```powershell
uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Or from inside the `backend/` directory:

```powershell
cd backend
uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

---

## 4. Interactive API Documentation (Swagger)

Once the backend server is running, access the interactive OpenAPI/Swagger UI at:
- **Swagger Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **OpenAPI JSON Schema:** [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

---

## 5. Key API Capabilities

1. **Authentication:**
   - `POST /auth/register`: User registration with Argon2id password hashing.
   - `POST /auth/login`: Authenticates credentials and returns signed JWT access tokens.
2. **IDS Inference:**
   - `POST /predict`: Single network flow prediction with automatic incident persistence.
   - `POST /predict/batch`: Batch flow predictions with atomic bulk incident persistence.
   - `POST /upload/csv`: Validates and classifies 41-feature NSL-KDD CSV files with incident storage.
3. **Explainability & Security Intelligence:**
   - `POST /explain`: Localized KernelSHAP feature contributions and zero-day context.
   - `POST /security-analysis`: RAG-grounded threat analysis retrieving from MITRE ATT&CK, CISA KEV, and NIST SP 800-61.
4. **Incident & Report Management:**
   - `GET /incidents`: Paginated incident history filtered by risk level, class, source, or alert status.
   - `GET /incidents/{incident_id}`: Detailed incident view with raw flow attributes, SHAP, and RAG data.
   - `DELETE /incidents/{incident_id}`: User-isolated incident deletion.
   - `GET /incidents/{incident_id}/report`: Streams a downloadable, publication-grade multi-page PDF security report.
