import json
import os
import threading
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ai.artha_ai_layer import ArthaIAILayer
from src.ai.company_ai_layer import CompanyAILayer
from src.orchestration.decision_pipeline import ArthaIQDecisionPipeline
from src.quantum.qbel_inference import run_qbel_inference


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


DEFAULT_INDIVIDUAL_FEATURES = [
    "current_dpd",
    "missed_emi_6m",
    "on_time_payment_ratio_12m",
    "dpd_trend_slope_30d",
    "response_rate",
    "broken_ptp_count_90d",
]


class IndividualRequest(BaseModel):
    customer_id: Optional[str] = Field(default=None)

    class Config:
        extra = "allow"


class CompanyRequest(BaseModel):
    company_id: Optional[str] = Field(default=None)

    class Config:
        extra = "allow"


class QBELRequest(BaseModel):
    features: Optional[Dict[str, Any]] = None


class Settings(BaseModel):
    individual_ai_path: str = os.path.join(PROJECT_ROOT, "artha_ai_artifacts.pkl")
    individual_qbel_params: str = os.path.join(PROJECT_ROOT, "data", "processed", "qbel_params.npy")
    individual_qbel_meta: str = os.path.join(PROJECT_ROOT, "data", "processed", "qbel_meta.json")
    company_ai_path: str = os.path.join(PROJECT_ROOT, "artha_company_ai_artifacts.pkl")
    company_qbel_params: str = os.path.join(PROJECT_ROOT, "data", "processed", "qbel_company_params.npy")
    company_qbel_meta: str = os.path.join(PROJECT_ROOT, "data", "processed", "qbel_company_meta.json")


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._individual_ai: Optional[ArthaIAILayer] = None
        self._company_ai: Optional[CompanyAILayer] = None
        self._individual_params: Optional[np.ndarray] = None
        self._company_params: Optional[np.ndarray] = None
        self._individual_meta: Optional[Dict[str, Any]] = None
        self._company_meta: Optional[Dict[str, Any]] = None

    def _load_json(self, path: str) -> Optional[Dict[str, Any]]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def load_individual(self) -> None:
        with self._lock:
            if self._individual_ai is None:
                if not os.path.exists(self.settings.individual_ai_path):
                    raise FileNotFoundError(self.settings.individual_ai_path)
                ai = ArthaIAILayer()
                ai.load_model(self.settings.individual_ai_path)
                self._individual_ai = ai

            if self._individual_params is None:
                if not os.path.exists(self.settings.individual_qbel_params):
                    raise FileNotFoundError(self.settings.individual_qbel_params)
                self._individual_params = np.load(self.settings.individual_qbel_params)

            if self._individual_meta is None:
                self._individual_meta = self._load_json(self.settings.individual_qbel_meta)

    def load_company(self) -> None:
        with self._lock:
            if self._company_ai is None:
                if not os.path.exists(self.settings.company_ai_path):
                    raise FileNotFoundError(self.settings.company_ai_path)
                ai = CompanyAILayer()
                ai.load_model(self.settings.company_ai_path)
                self._company_ai = ai

            if self._company_params is None:
                if not os.path.exists(self.settings.company_qbel_params):
                    raise FileNotFoundError(self.settings.company_qbel_params)
                self._company_params = np.load(self.settings.company_qbel_params)

            if self._company_meta is None:
                self._company_meta = self._load_json(self.settings.company_qbel_meta)

    def reload_all(self) -> None:
        with self._lock:
            self._individual_ai = None
            self._company_ai = None
            self._individual_params = None
            self._company_params = None
            self._individual_meta = None
            self._company_meta = None

    def individual_pipeline(self) -> ArthaIQDecisionPipeline:
        self.load_individual()
        return ArthaIQDecisionPipeline(
            ai_layer=self._individual_ai,
            qbel_params=self._individual_params,
            qbel_meta_path=self.settings.individual_qbel_meta,
        )

    def company_pipeline(self) -> ArthaIQDecisionPipeline:
        self.load_company()
        return ArthaIQDecisionPipeline(
            ai_layer=self._company_ai,
            qbel_params=self._company_params,
            qbel_meta_path=self.settings.company_qbel_meta,
        )

    def individual_qbel(self) -> Dict[str, Any]:
        self.load_individual()
        return {
            "params": self._individual_params,
            "meta": self._individual_meta,
        }

    def company_qbel(self) -> Dict[str, Any]:
        self.load_company()
        return {
            "params": self._company_params,
            "meta": self._company_meta,
        }


settings = Settings()
models = ModelManager(settings)

app = FastAPI(title="ArthaIQ Backend", version="1.0.0")


def _feature_vector(payload: Dict[str, Any], meta: Optional[Dict[str, Any]]) -> np.ndarray:
    feature_cols = None
    if meta and "feature_cols" in meta:
        feature_cols = meta["feature_cols"]
    else:
        feature_cols = DEFAULT_INDIVIDUAL_FEATURES

    return np.array([payload.get(col, 0.0) for col in feature_cols], dtype=float)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/models/status")
def model_status() -> Dict[str, Any]:
    return {
        "individual": {
            "ai": os.path.exists(settings.individual_ai_path),
            "qbel_params": os.path.exists(settings.individual_qbel_params),
            "qbel_meta": os.path.exists(settings.individual_qbel_meta),
        },
        "company": {
            "ai": os.path.exists(settings.company_ai_path),
            "qbel_params": os.path.exists(settings.company_qbel_params),
            "qbel_meta": os.path.exists(settings.company_qbel_meta),
        },
    }


@app.post("/api/v1/models/reload")
def reload_models() -> Dict[str, str]:
    models.reload_all()
    return {"status": "reloaded"}


@app.post("/api/v1/individual/ai-predict")
def individual_ai_predict(payload: IndividualRequest) -> Dict[str, Any]:
    try:
        models.load_individual()
        return models._individual_ai.predict(payload.dict())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")


@app.post("/api/v1/company/ai-predict")
def company_ai_predict(payload: CompanyRequest) -> Dict[str, Any]:
    try:
        models.load_company()
        return models._company_ai.predict(payload.dict())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")


@app.post("/api/v1/individual/qbel")
def individual_qbel_predict(payload: QBELRequest) -> Dict[str, Any]:
    try:
        qbel = models.individual_qbel()
        features = _feature_vector(payload.features or {}, qbel["meta"])
        return run_qbel_inference(features=features, trained_params=qbel["params"], meta=qbel["meta"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")


@app.post("/api/v1/company/qbel")
def company_qbel_predict(payload: QBELRequest) -> Dict[str, Any]:
    try:
        qbel = models.company_qbel()
        features = _feature_vector(payload.features or {}, qbel["meta"])
        return run_qbel_inference(features=features, trained_params=qbel["params"], meta=qbel["meta"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")


@app.post("/api/v1/individual/decision")
def individual_decision(payload: IndividualRequest) -> Dict[str, Any]:
    try:
        pipeline = models.individual_pipeline()
        return pipeline.run(payload.dict())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")


@app.post("/api/v1/company/decision")
def company_decision(payload: CompanyRequest) -> Dict[str, Any]:
    try:
        pipeline = models.company_pipeline()
        return pipeline.run(payload.dict())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Missing model file: {exc}")
