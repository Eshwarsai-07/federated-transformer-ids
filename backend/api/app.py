
import os
import sys
import io
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from scipy.sparse import issparse
from joblib import load
from sqlalchemy.orm import Session
from sqlalchemy import desc, func

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "api") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "api"))

logger = logging.getLogger("ids_api")

from model import load_model
from schemas import (
    FlowRequest,
    BatchFlowRequest,
    ExplainRequest,
    ExplainResponse,
    SecurityAnalysisRequest,
    UserRegisterRequest,
    UserResponse,
    UserLoginRequest,
    TokenResponse,
    CSVUploadResponse,
    IncidentSummary,
    IncidentDetail,
    IncidentListResponse,
    IncidentDeleteResponse
)
from explainer import SHAPExplainerService
from security_analyzer import SecurityAnalyzer, SecurityAnalysisResult
from data.retrieval.retriever import SecurityKnowledgeRetriever
from database import init_db, get_db, User, Incident
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user
)
from csv_validator import (
    validate_and_parse_csv,
    CSVValidationError,
    DEFAULT_MAX_FILE_SIZE_BYTES
)
from report_generator import generate_incident_pdf

# Initialize database schema
init_db()

CHECKPOINT_PATH = (
    BASE_DIR / "checkpoints" /
    "dual_head_federated_transformer.pt"
)

PREPROCESSOR_PATH = (
    BASE_DIR / "processed_data" / "preprocessor.pkl"
)

CONFIG_PATH = (
    BASE_DIR / "checkpoints" / "risk_engine_config.json"
)

BACKGROUND_PATH = (
    BASE_DIR / "processed_data" / "shap_background.npy"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

N_MC_PASSES = 20
EPS = 1e-10

app = FastAPI(
    title="Federated Transformer IDS API",
    description="Risk-aware intrusion detection and zero-day analysis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# Centralized Exception Handlers
# --------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Standardized handler for explicit HTTP exceptions.
    Preserves exact status codes, headers (such as WWW-Authenticate: Bearer), and details.
    """
    headers = getattr(exc, "headers", None)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": {
                "type": "HTTPException",
                "status_code": exc.status_code,
                "detail": exc.detail
            }
        },
        headers=headers
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Standardized handler for FastAPI / Pydantic request schema validation errors.
    Returns clean field-level error messages without exposing internal traceback.
    """
    errors = []
    for err in exc.errors():
        loc = " -> ".join(str(l) for l in err.get("loc", []))
        msg = err.get("msg", "Validation error")
        errors.append(f"{loc}: {msg}")

    detail_message = "; ".join(errors) if errors else "Request validation failed."
    logger.warning(f"Request validation error on {request.url.path}: {detail_message}")

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "error": {
                "type": "ValidationError",
                "status_code": 422,
                "detail": detail_message,
                "errors": exc.errors()
            }
        }
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Standardized handler for unexpected server-side exceptions.
    Logs the underlying error securely without leaking secrets, internal file paths,
    database connection strings, or stack traces to the API client.
    """
    logger.error(f"Unhandled server error on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": {
                "type": "InternalServerError",
                "status_code": 500,
                "detail": "An internal server error occurred. Please contact the system administrator."
            }
        }
    )



# --------------------------------------------------
# Load artifacts once during application startup
# --------------------------------------------------

preprocessor = load(PREPROCESSOR_PATH)

with open(CONFIG_PATH) as f:
    risk_config = json.load(f)

model = load_model(str(CHECKPOINT_PATH), DEVICE)

explainer_service = SHAPExplainerService(
    model=model,
    preprocessor=preprocessor,
    class_names=risk_config["class_names"],
    background_path=BACKGROUND_PATH,
    device=DEVICE
)

VECTOR_STORE_DIR = BASE_DIR / "data" / "knowledge_base" / "processed" / "vector_store"

rag_retriever = SecurityKnowledgeRetriever(
    vector_store_dir=VECTOR_STORE_DIR,
    device="cpu"
)

security_analyzer = SecurityAnalyzer(
    retriever=rag_retriever,
    api_key=os.getenv("GROQ_API_KEY", "").strip(),
    model_name=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
    timeout=float(os.getenv("GROQ_TIMEOUT", "30.0")),
    top_k=int(os.getenv("RAG_TOP_K", "5"))
)

FEATURE_NAMES = list(preprocessor.feature_names_in_)
CLASS_NAMES = risk_config["class_names"]

RISK_WEIGHTS = risk_config["risk_formula"]

OOD_THRESHOLD = risk_config["anomaly_normalization"]["ood_threshold"]

RISK_THRESHOLD = risk_config["risk_threshold"]

NORMAL_INDEX = CLASS_NAMES.index("Normal")

NUM_FEATURES = len(FEATURE_NAMES)


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

def preprocess_flows(flows):
    rows = []

    for flow in flows:
        missing = set(FEATURE_NAMES) - set(flow.keys())
        extra = set(flow.keys()) - set(FEATURE_NAMES)

        if missing:
            raise ValueError(
                f"Missing features: {sorted(missing)}"
            )

        if extra:
            raise ValueError(
                f"Unexpected features: {sorted(extra)}"
            )

        rows.append({
            feature: flow[feature]
            for feature in FEATURE_NAMES
        })

    dataframe = pd.DataFrame(
        rows,
        columns=FEATURE_NAMES
    )

    transformed = preprocessor.transform(dataframe)

    if issparse(transformed):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=np.float32
    )

    if transformed.shape[1] != 122:
        raise ValueError(
            f"Expected 122 transformed features, got "
            f"{transformed.shape[1]}"
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Input contains invalid or non-finite values"
        )

    return torch.tensor(
        transformed,
        dtype=torch.float32,
        device=DEVICE
    )


# --------------------------------------------------
# Inference and uncertainty
# --------------------------------------------------

@torch.no_grad()
def run_inference(x):
    model.eval()

    # Deterministic anomaly score
    logits, anomaly_scores = model.compute_anomaly_score(x)

    # MC Dropout: activate Transformer dropout only
    model.eval()

    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.TransformerEncoderLayer)):
            module.train()

    probability_samples = []

    for _ in range(N_MC_PASSES):
        output = model(x)
        pass_logits = output[0]

        probabilities = torch.softmax(
            pass_logits,
            dim=-1
        )

        probability_samples.append(probabilities)

    # Restore deterministic evaluation mode
    model.eval()

    probability_samples = torch.stack(
        probability_samples,
        dim=0
    )

    mean_probabilities = probability_samples.mean(dim=0)

    predictive_entropy = -(
        mean_probabilities *
        torch.log(mean_probabilities + EPS)
    ).sum(dim=-1)

    individual_entropy = -(
        probability_samples *
        torch.log(probability_samples + EPS)
    ).sum(dim=-1)

    expected_entropy = individual_entropy.mean(dim=0)

    mutual_information = (
        predictive_entropy - expected_entropy
    )

    confidence, predictions = mean_probabilities.max(dim=-1)

    # --------------------------------------------------
    # Risk fusion
    # --------------------------------------------------

    attack_probability = (
        1.0 - mean_probabilities[:, NORMAL_INDEX]
    )

    normalized_anomaly = torch.clamp(
        anomaly_scores / OOD_THRESHOLD,
        min=0,
        max=1
    )

    normalized_uncertainty = torch.clamp(
        predictive_entropy / np.log(len(CLASS_NAMES)),
        min=0,
        max=1
    )

    risk = 100.0 * (
        RISK_WEIGHTS["attack_probability_weight"]
        * attack_probability
        +
        RISK_WEIGHTS["anomaly_score_weight"]
        * normalized_anomaly
        +
        RISK_WEIGHTS["uncertainty_weight"]
        * normalized_uncertainty
    )

    results = []

    for i in range(len(x)):
        risk_value = float(risk[i].item())

        if risk_value < 25:
            level = "LOW"
        elif risk_value < 50:
            level = "MEDIUM"
        elif risk_value < 75:
            level = "HIGH"
        else:
            level = "CRITICAL"

        results.append({
            "predicted_class": CLASS_NAMES[
                int(predictions[i].item())
            ],
            "class_probabilities": {
                CLASS_NAMES[j]: float(
                    mean_probabilities[i, j].item()
                )
                for j in range(len(CLASS_NAMES))
            },
            "confidence": float(confidence[i].item()),
            "anomaly_score": float(
                anomaly_scores[i].item()
            ),
            "anomaly_detected": bool(
                anomaly_scores[i].item() >= OOD_THRESHOLD
            ),
            "predictive_entropy": float(
                predictive_entropy[i].item()
            ),
            "mutual_information": float(
                mutual_information[i].item()
            ),
            "attack_probability": float(
                attack_probability[i].item()
            ),
            "risk_score": risk_value,
            "risk_level": level,
            "alert": bool(
                risk_value >= RISK_THRESHOLD
            )
        })

    return results


# --------------------------------------------------
# API endpoints
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "Federated Transformer IDS",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None
    }


# --------------------------------------------------
# Authentication Endpoints (Public)
# --------------------------------------------------

@app.post(
    "/auth/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user"
)
def register(request: UserRegisterRequest, db: Session = Depends(get_db)):
    # Enforce unique email address
    existing = db.query(User).filter(User.email == request.email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An account with this email address already exists."
        )

    # Securely hash password using Argon2id
    pwd_hash = hash_password(request.password)

    new_user = User(
        username=request.username,
        email=request.email,
        password_hash=pwd_hash,
        is_active=True
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


@app.post(
    "/auth/login",
    response_model=TokenResponse,
    summary="Authenticate user and obtain JWT access token"
)
def login(request: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == request.email).first()
    if user is None or not verify_password(request.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    token, expires_in = create_access_token(
        subject=user.id,
        extra_claims={"email": user.email, "username": user.username}
    )

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user)
    )


# --------------------------------------------------
# Protected Application Endpoints (Requires Valid JWT)
# --------------------------------------------------

@app.get("/model/info")
def model_info(current_user: User = Depends(get_current_user)):
    return {
        "model": "DualHeadRiskTransformer",
        "input_features": NUM_FEATURES,
        "transformed_features": 122,
        "classes": CLASS_NAMES,
        "mc_dropout_passes": N_MC_PASSES,
        "risk_threshold": RISK_THRESHOLD,
        "anomaly_threshold": OOD_THRESHOLD,
        "device": str(DEVICE)
    }


@app.post("/predict")
def predict(
    request: FlowRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        x = preprocess_flows([request.features])
        result = run_inference(x)
        prediction_data = result[0]

        # Automatically persist as an incident associated with the authenticated user
        incident = Incident(
            user_id=current_user.id,
            predicted_class=prediction_data["predicted_class"],
            confidence=prediction_data["confidence"],
            class_probabilities=prediction_data["class_probabilities"],
            anomaly_score=prediction_data["anomaly_score"],
            anomaly_detected=prediction_data["anomaly_detected"],
            predictive_entropy=prediction_data["predictive_entropy"],
            mutual_information=prediction_data["mutual_information"],
            attack_probability=prediction_data["attack_probability"],
            risk_score=prediction_data["risk_score"],
            risk_level=prediction_data["risk_level"],
            alert=prediction_data["alert"],
            source="single",
            flow_features=request.features
        )
        db.add(incident)
        db.commit()
        db.refresh(incident)

        return {
            "success": True,
            "incident_id": incident.incident_id,
            "prediction": prediction_data
        }

    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to record prediction incident: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to record prediction incident in database."
        )


@app.post("/predict/batch")
def predict_batch(
    request: BatchFlowRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        x = preprocess_flows(request.flows)
        results = run_inference(x)

        # Bulk insert incidents efficiently within a single transaction
        incidents_to_add = []
        for flow_feat, pred in zip(request.flows, results):
            incident = Incident(
                user_id=current_user.id,
                predicted_class=pred["predicted_class"],
                confidence=pred["confidence"],
                class_probabilities=pred["class_probabilities"],
                anomaly_score=pred["anomaly_score"],
                anomaly_detected=pred["anomaly_detected"],
                predictive_entropy=pred["predictive_entropy"],
                mutual_information=pred["mutual_information"],
                attack_probability=pred["attack_probability"],
                risk_score=pred["risk_score"],
                risk_level=pred["risk_level"],
                alert=pred["alert"],
                source="batch",
                flow_features=flow_feat
            )
            incidents_to_add.append(incident)

        db.add_all(incidents_to_add)
        db.commit()

        return {
            "success": True,
            "total_flows": len(results),
            "stored_incidents": len(incidents_to_add),
            "predictions": results
        }

    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to record batch prediction incidents: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to record batch prediction incidents in database."
        )


@app.post("/explain", response_model=ExplainResponse)
def explain(
    request: ExplainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        # 1. Apply the existing fitted preprocessing pipeline
        x = preprocess_flows([request.features])

        # 2. Obtain existing model prediction (with deterministic anomaly score & MC dropout confidence)
        inference_result = run_inference(x)[0]

        # 3. Generate SHAP explanations for selected or predicted class
        explanation = explainer_service.explain(
            raw_flow=request.features,
            transformed_tensor=x,
            predicted_class=inference_result["predicted_class"],
            confidence=inference_result["confidence"],
            target_class=request.target_class,
            anomaly_detected=inference_result["anomaly_detected"],
            anomaly_score=inference_result["anomaly_score"],
            ood_threshold=OOD_THRESHOLD
        )

        # 4. Optional association with existing incident
        if request.incident_id:
            incident = db.query(Incident).filter(
                Incident.incident_id == request.incident_id,
                Incident.user_id == current_user.id
            ).first()
            if incident:
                incident.shap_explanation = explanation.model_dump()
                db.commit()

        return explanation

    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )


@app.post("/security-analysis", response_model=SecurityAnalysisResult)
def security_analysis(
    request: SecurityAnalysisRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    RAG-based cybersecurity analysis endpoint.
    Consumes pre-computed IDS predictions and SHAP explainability attributions.
    Retrieves authoritative evidence from the local cybersecurity knowledge base
    and synthesizes structured, evidence-grounded incident analysis.

    Optionally associates the generated security analysis with an existing incident record
    belonging to the authenticated user.
    """
    try:
        # 1. Verify knowledge base vector index availability
        if not security_analyzer.retriever.is_index_available():
            raise HTTPException(
                status_code=503,
                detail=(
                    "Knowledge base vector index has not been generated or is incomplete. "
                    "Please ensure Stage 2 indexing is completed before requesting security analysis."
                )
            )

        # 2. Extract SHAP features as dicts
        top_features_dicts = [feat.model_dump() for feat in request.top_features]

        # 3. Execute RAG security analysis
        result = security_analyzer.analyze(
            predicted_class=request.predicted_class,
            confidence=request.confidence,
            risk_score=request.risk_score,
            risk_level=request.risk_level,
            anomaly_detected=request.anomaly_detected,
            anomaly_score=request.anomaly_score,
            top_features=top_features_dicts,
            predictive_entropy=request.predictive_entropy,
            base_value=request.base_value,
            flow_metadata=request.flow_metadata,
            top_k=request.top_k
        )

        # 4. Optional association with existing incident
        if request.incident_id:
            incident = db.query(Incident).filter(
                Incident.incident_id == request.incident_id,
                Incident.user_id == current_user.id
            ).first()
            if incident:
                result.incident_id = incident.incident_id
                incident.security_analysis = result.model_dump()
                if top_features_dicts:
                    incident.shap_explanation = {"top_features": top_features_dicts}
                db.commit()

        return result

    except HTTPException:
        raise
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )
    except TimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail="Security analysis timed out while contacting LLM provider."
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Unexpected error during security analysis: {e}")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during security analysis."
        )


# --------------------------------------------------
# CSV Traffic Upload Endpoint (Protected)
# --------------------------------------------------

@app.post(
    "/upload/csv",
    response_model=CSVUploadResponse,
    summary="Upload and classify network traffic CSV dataset",
    description=(
        "Accepts a CSV dataset of network traffic flows, validates that all 41 canonical NSL-KDD "
        "feature columns exist and conform to expected data types and categories, and executes "
        "batched intrusion detection and risk scoring using the Dual-Head Transformer pipeline.\n\n"
        "**Requirements:**\n"
        "- Authentication: Bearer JWT token required\n"
        "- File Format: Standard comma-separated `.csv`\n"
        "- File Size Limit: Configurable via `MAX_CSV_UPLOAD_MB` (default 25 MB)\n"
        "- Batch Limit: Up to 5,000 flows per upload\n"
        "- Validation: All-or-nothing (rejects entire upload if any column or row is invalid)\n"
        "- Target Columns: Optional label/difficulty columns in NSL-KDD are safely ignored during inference."
    )
)
async def upload_csv(
    file: UploadFile = File(
        ...,
        description="CSV file containing NSL-KDD network traffic flows"
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # 1. Validate file extension
    display_filename = Path(file.filename or "upload.csv").name
    if not display_filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only .csv files are accepted."
        )

    # 2. Enforce file size limit while streaming into memory
    max_upload_bytes = int(os.getenv("MAX_CSV_UPLOAD_MB", "25")) * 1024 * 1024
    content = bytearray()
    chunk_size = 1024 * 1024  # 1 MB chunks

    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            content.extend(chunk)
            if len(content) > max_upload_bytes:
                max_mb = max_upload_bytes // (1024 * 1024)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Uploaded file exceeds maximum permitted size of {max_mb} MB."
                )
    finally:
        await file.close()

    raw_bytes = bytes(content)

    # 3. Validate CSV structure, columns, and data values
    try:
        parsed_flows = validate_and_parse_csv(raw_bytes)
    except CSVValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Failed to parse uploaded CSV: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Malformed CSV content: {e}"
        )

    # 4. Process flows through existing preprocessing and inference pipeline in batches
    try:
        # Preprocess and infer in batches of 256 to ensure low memory footprint
        batch_size = 256
        all_predictions = []

        for i in range(0, len(parsed_flows), batch_size):
            flow_batch = parsed_flows[i:i + batch_size]
            x_batch = preprocess_flows(flow_batch)
            batch_results = run_inference(x_batch)
            all_predictions.extend(batch_results)

        # 5. Persist all predictions as incidents only after complete validation & inference succeeds
        incidents_to_add = []
        for flow_feat, pred in zip(parsed_flows, all_predictions):
            incident = Incident(
                user_id=current_user.id,
                predicted_class=pred["predicted_class"],
                confidence=pred["confidence"],
                class_probabilities=pred["class_probabilities"],
                anomaly_score=pred["anomaly_score"],
                anomaly_detected=pred["anomaly_detected"],
                predictive_entropy=pred["predictive_entropy"],
                mutual_information=pred["mutual_information"],
                attack_probability=pred["attack_probability"],
                risk_score=pred["risk_score"],
                risk_level=pred["risk_level"],
                alert=pred["alert"],
                source="csv_upload",
                flow_features=flow_feat
            )
            incidents_to_add.append(incident)

        db.add_all(incidents_to_add)
        db.commit()

        return CSVUploadResponse(
            success=True,
            filename=display_filename,
            total_records=len(parsed_flows),
            processed_records=len(all_predictions),
            failed_records=0,
            predictions=all_predictions
        )

    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Preprocessing or inference failed: {str(e)}"
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Unexpected error during CSV classification/persistence: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during model inference or incident persistence."
        )


# --------------------------------------------------
# Incident History, Details & Deletion Endpoints
# --------------------------------------------------

@app.get(
    "/incidents",
    response_model=IncidentListResponse,
    summary="Retrieve paginated incident history",
    description=(
        "Returns a paginated list of security incidents associated with the authenticated user. "
        "Supports filtering by risk level, predicted class, detection source, anomaly flag, alert status, "
        "and date range. Results are sorted with newest incidents first."
    )
)
def list_incidents(
    page: int = Query(1, ge=1, description="Page number (starts at 1)"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (max 100)"),
    risk_level: str | None = Query(None, description="Filter by risk level (e.g. LOW, MEDIUM, HIGH, CRITICAL)"),
    predicted_class: str | None = Query(None, description="Filter by predicted class (e.g. Normal, DoS, Probe, R2L, U2R)"),
    source: str | None = Query(None, description="Filter by source (single, batch, csv_upload)"),
    anomaly_detected: bool | None = Query(None, description="Filter by anomaly/zero-day detection flag"),
    alert: bool | None = Query(None, description="Filter by high risk alert status"),
    start_date: datetime | None = Query(None, description="Filter incidents created on or after this UTC timestamp"),
    end_date: datetime | None = Query(None, description="Filter incidents created on or before this UTC timestamp"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    query = db.query(Incident).filter(Incident.user_id == current_user.id)

    if risk_level:
        query = query.filter(Incident.risk_level == risk_level.upper())
    if predicted_class:
        query = query.filter(Incident.predicted_class == predicted_class)
    if source:
        query = query.filter(Incident.source == source)
    if anomaly_detected is not None:
        query = query.filter(Incident.anomaly_detected == anomaly_detected)
    if alert is not None:
        query = query.filter(Incident.alert == alert)
    if start_date:
        query = query.filter(Incident.created_at >= start_date)
    if end_date:
        query = query.filter(Incident.created_at <= end_date)

    total = query.count()
    total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 1

    records = query.order_by(desc(Incident.created_at)).offset((page - 1) * page_size).limit(page_size).all()

    summaries = [
        IncidentSummary(
            incident_id=rec.incident_id,
            predicted_class=rec.predicted_class,
            confidence=rec.confidence,
            anomaly_score=rec.anomaly_score,
            anomaly_detected=rec.anomaly_detected,
            risk_score=rec.risk_score,
            risk_level=rec.risk_level,
            alert=rec.alert,
            source=rec.source,
            has_shap=rec.shap_explanation is not None,
            has_security_analysis=rec.security_analysis is not None,
            created_at=rec.created_at
        )
        for rec in records
    ]

    return IncidentListResponse(
        success=True,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        incidents=summaries
    )


@app.get(
    "/incidents/{incident_id}",
    response_model=IncidentDetail,
    summary="Get detailed incident by ID",
    description=(
        "Retrieves complete details for a single incident, including input flow features, "
        "prediction outputs, uncertainty metrics, and any attached SHAP or RAG security analysis results. "
        "Strictly accessible only to the owner of the incident."
    )
)
def get_incident_detail(
    incident_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    incident = db.query(Incident).filter(
        Incident.incident_id == incident_id,
        Incident.user_id == current_user.id
    ).first()

    if not incident:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found or access denied."
        )

    return incident


@app.delete(
    "/incidents/{incident_id}",
    response_model=IncidentDeleteResponse,
    summary="Delete an incident by ID",
    description=(
        "Deletes an incident record belonging to the authenticated user. "
        "Returns 404 if the incident does not exist or belongs to another user."
    )
)
def delete_incident(
    incident_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    incident = db.query(Incident).filter(
        Incident.incident_id == incident_id,
        Incident.user_id == current_user.id
    ).first()

    if not incident:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found or access denied."
        )

    db.delete(incident)
    db.commit()

    return IncidentDeleteResponse(
        success=True,
        message=f"Incident {incident_id} successfully deleted.",
        incident_id=incident_id
    )


# --------------------------------------------------
# Incident PDF Security Report Download Endpoint
# --------------------------------------------------

@app.get(
    "/incidents/{incident_id}/report",
    summary="Download PDF security incident report",
    description=(
        "Generates and streams an authenticated, professional multi-page PDF security assessment report "
        "for the specified incident. Synthesizes prediction outputs, anomaly/zero-day metrics, "
        "localized SHAP attributions, authoritative RAG intelligence citations, and defensive mitigation "
        "recommendations into a downloadable A4 PDF document.\n\n"
        "**Access Control:** Strictly restricted to the owner of the incident.\n"
        "**Media Type:** `application/pdf`"
    ),
    responses={
        200: {
            "content": {"application/pdf": {}},
            "description": "Binary PDF document stream for download."
        },
        401: {"description": "Missing, invalid, or expired JWT bearer token."},
        404: {"description": "Incident not found or does not belong to the authenticated user."},
        500: {"description": "Internal error occurred during PDF synthesis."}
    }
)
def download_incident_report(
    incident_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # 1. Verify existence and enforce strict user ownership
    incident = db.query(Incident).filter(
        Incident.incident_id == incident_id,
        Incident.user_id == current_user.id
    ).first()

    if not incident:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found or access denied."
        )

    # 2. Build PDF report in-memory via ReportLab
    try:
        pdf_bytes = generate_incident_pdf(incident)
    except Exception as e:
        logger.error(f"Failed to generate PDF incident report for {incident_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while compiling the PDF security report."
        )

    # 3. Stream binary response without storing temporary files on disk
    filename = f"Incident_Report_{incident.incident_id}.pdf"
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Content-Type": "application/pdf"
    }

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers=headers
    )



