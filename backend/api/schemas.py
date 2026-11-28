
import re
from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field, field_validator


class FlowRequest(BaseModel):
    features: dict[str, Any]


class BatchFlowRequest(BaseModel):
    flows: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=256
    )


class FeatureContribution(BaseModel):
    feature: str
    raw_value: Any
    shap_value: float
    contribution: str


class ZeroDayContext(BaseModel):
    anomaly_detected: bool
    anomaly_score: float
    ood_threshold: float
    disclaimer: str


class ExplainRequest(BaseModel):
    incident_id: str | None = Field(default=None, description="Optional incident ID to associate this SHAP explanation with")
    features: dict[str, Any]
    target_class: str | None = None


class ExplainResponse(BaseModel):
    success: bool
    predicted_class: str
    confidence: float
    explanation_target: str
    base_value: float
    top_features: list[FeatureContribution]
    zero_day_context: ZeroDayContext


# ---------------------------------------------------------------------------
# Stage 3/4 Security Analysis Schemas
# ---------------------------------------------------------------------------

class SecurityAnalysisRequest(BaseModel):
    incident_id: str | None = Field(default=None, description="Optional incident ID to associate this security analysis with")
    predicted_class: str
    confidence: float
    risk_score: float
    risk_level: str
    anomaly_detected: bool
    anomaly_score: float
    predictive_entropy: float = 0.0
    base_value: float = 0.0
    top_features: list[FeatureContribution] = Field(default_factory=list)
    flow_metadata: dict[str, Any] | None = None
    top_k: int = 5


# ---------------------------------------------------------------------------
# Authentication & Authorization Schemas
# ---------------------------------------------------------------------------

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, description="Username (3-50 chars)")
    email: str = Field(..., description="Valid unique email address")
    password: str = Field(..., min_length=8, max_length=128, description="Password (min 8 chars)")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        clean = v.strip().lower()
        if not EMAIL_REGEX.match(clean):
            raise ValueError("Invalid email address format.")
        return clean

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        clean = v.strip()
        if len(clean) < 3:
            raise ValueError("Username must be at least 3 characters.")
        if not re.match(r"^[a-zA-Z0-9_.-]+$", clean):
            raise ValueError("Username can only contain alphanumeric characters, underscores, dots, or hyphens.")
        return clean


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    created_at: datetime
    is_active: bool

    model_config = {"from_attributes": True}


class UserLoginRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


# ---------------------------------------------------------------------------
# CSV Traffic Upload Schemas
# ---------------------------------------------------------------------------

class FlowPredictionResult(BaseModel):
    predicted_class: str
    class_probabilities: dict[str, float]
    confidence: float
    anomaly_score: float
    anomaly_detected: bool
    predictive_entropy: float
    mutual_information: float
    attack_probability: float
    risk_score: float
    risk_level: str
    alert: bool


class CSVUploadResponse(BaseModel):
    success: bool
    filename: str
    total_records: int
    processed_records: int
    failed_records: int = 0
    predictions: list[FlowPredictionResult]


# ---------------------------------------------------------------------------
# Incident History & Details Schemas
# ---------------------------------------------------------------------------

class IncidentSummary(BaseModel):
    incident_id: str
    predicted_class: str
    confidence: float
    anomaly_score: float
    anomaly_detected: bool
    risk_score: float
    risk_level: str
    alert: bool
    source: str
    has_shap: bool = False
    has_security_analysis: bool = False
    created_at: datetime

    model_config = {"from_attributes": True}


class IncidentDetail(BaseModel):
    incident_id: str
    user_id: int
    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    anomaly_score: float
    anomaly_detected: bool
    predictive_entropy: float
    mutual_information: float
    attack_probability: float
    risk_score: float
    risk_level: str
    alert: bool
    source: str
    flow_features: dict[str, Any] | None = None
    shap_explanation: dict[str, Any] | None = None
    security_analysis: dict[str, Any] | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class IncidentListResponse(BaseModel):
    success: bool
    total: int
    page: int
    page_size: int
    total_pages: int
    incidents: list[IncidentSummary]


class IncidentDeleteResponse(BaseModel):
    success: bool
    message: str
    incident_id: str


