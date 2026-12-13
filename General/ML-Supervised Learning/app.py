"""
Supervised Learning Studio - FastAPI Application Server
Regression, Classification, Split Validation, and Model Interpretation API (Port 8170).
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from supervised_engine import (
    RegressionEngine,
    ClassificationEngine,
    SplitValidationEngine,
    InterpretationEngine,
    HOUSING_SPEC,
    LOAN_SPEC,
    summarize_dataset,
)

app = FastAPI(
    title="Supervised Learning Studio",
    description="Interactive Lab for Regression, Classification, Split Validation, and Model Interpretation",
    version="2.0.0",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

regression_engine = RegressionEngine()
classification_engine = ClassificationEngine()
split_engine = SplitValidationEngine()
interpretation_engine = InterpretationEngine()

# Pre-train baseline models at startup
regression_engine.train_model(algorithm="linear")
classification_engine.train_model(threshold=0.5)


class RegressionTrainRequest(BaseModel):
    algorithm: str = Field("linear", description="linear, ridge, or lasso")
    alpha: float = Field(1.0, ge=0.001, le=100.0)
    test_size: float = Field(0.2, ge=0.1, le=0.5)


class RegressionAlphaSweepRequest(BaseModel):
    algorithm: str = Field("ridge", description="ridge or lasso")
    test_size: float = Field(0.2, ge=0.1, le=0.5)


class RegressionPredictRequest(BaseModel):
    square_feet: float = Field(2200.0, ge=500.0, le=10000.0)
    bedrooms: float = Field(3.0, ge=1.0, le=10.0)
    bathrooms: float = Field(2.5, ge=1.0, le=8.0)
    distance_miles: float = Field(5.0, ge=0.5, le=50.0)
    school_rating: float = Field(8.0, ge=1.0, le=10.0)
    age_years: float = Field(10.0, ge=0.0, le=100.0)


class ClassificationTrainRequest(BaseModel):
    penalty: str = Field("l2", description="l1 or l2")
    c_param: float = Field(1.0, ge=0.01, le=100.0)
    threshold: float = Field(0.5, ge=0.05, le=0.95)
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    stratify: bool = Field(True)


class ThresholdTuneRequest(BaseModel):
    threshold: float = Field(0.5, ge=0.05, le=0.95)


class ClassificationPredictRequest(BaseModel):
    age: float = Field(35.0, ge=18.0, le=90.0)
    income_thousands: float = Field(75.0, ge=15.0, le=500.0)
    credit_score: float = Field(680.0, ge=300.0, le=850.0)
    debt_to_income: float = Field(0.35, ge=0.01, le=1.5)
    employment_years: float = Field(6.0, ge=0.0, le=45.0)
    loan_amount_thousands: float = Field(25.0, ge=1.0, le=200.0)
    prior_defaults: float = Field(0.0, ge=0.0, le=5.0)
    threshold: float = Field(0.5, ge=0.05, le=0.95)


class SplitCompareRequest(BaseModel):
    test_size: float = Field(0.25, ge=0.1, le=0.5)
    estimator: str = Field("ridge", description="ridge or linear")


class BiasVarianceRequest(BaseModel):
    max_degree: int = Field(8, ge=2, le=10)
    noise_level: float = Field(0.8, ge=0.1, le=3.0)


class InterpretVIFRequest(BaseModel):
    domain: str = Field("housing", description="housing or loan")


class InterpretPDPRequest(BaseModel):
    domain: str = Field("housing", description="housing or loan")
    feature_name: str = Field("square_feet")
    grid_resolution: int = Field(25, ge=10, le=50)


@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(TEMPLATES_DIR, "index.html"))


@app.get("/healthz")
async def health_check():
    return {
        "status": "healthy",
        "service": "Supervised Learning Studio",
        "version": "2.0.0",
        "port": 8170,
        "is_regression_trained": regression_engine.is_trained,
        "is_classification_trained": classification_engine.is_trained,
    }


@app.get("/api/overview")
async def get_overview():
    return {
        "title": "Supervised Learning Studio (Regression & Classification)",
        "datasets": {
            "housing_regression": {
                "records": len(regression_engine.df),
                "features": regression_engine.feature_cols,
                "target": regression_engine.target_col,
            },
            "loan_classification": {
                "records": len(classification_engine.df),
                "features": classification_engine.feature_cols,
                "target": classification_engine.target_col,
            },
        },
    }


@app.get("/api/datasets/summary")
async def get_datasets_summary():
    return {
        "housing": summarize_dataset(regression_engine.df, HOUSING_SPEC),
        "loan": summarize_dataset(classification_engine.df, LOAN_SPEC),
    }


@app.post("/api/regression/train")
async def train_regression(req: RegressionTrainRequest):
    try:
        result = regression_engine.train_model(
            algorithm=req.algorithm,
            alpha=req.alpha,
            test_size=req.test_size,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/regression/alpha-sweep")
async def sweep_regression_alpha(req: RegressionAlphaSweepRequest):
    try:
        result = regression_engine.sweep_regularization(
            algorithm=req.algorithm,
            test_size=req.test_size,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/regression/predict")
async def predict_regression(req: RegressionPredictRequest):
    result = regression_engine.predict_sample(req.model_dump())
    return JSONResponse(content=result)


@app.post("/api/classification/train")
async def train_classification(req: ClassificationTrainRequest):
    try:
        result = classification_engine.train_model(
            penalty=req.penalty,
            c_param=req.c_param,
            threshold=req.threshold,
            test_size=req.test_size,
            stratify=req.stratify,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/classification/threshold")
async def tune_classification_threshold(req: ThresholdTuneRequest):
    result = classification_engine.evaluate_at_threshold(threshold=req.threshold)
    return JSONResponse(content=result)


@app.post("/api/classification/predict")
async def predict_classification(req: ClassificationPredictRequest):
    features = req.model_dump(exclude={"threshold"})
    result = classification_engine.predict_sample(features, threshold=req.threshold)
    return JSONResponse(content=result)


@app.post("/api/split/compare")
async def compare_split(req: SplitCompareRequest):
    result = split_engine.compare_split_strategies(test_size=req.test_size)
    return JSONResponse(content=result)


@app.post("/api/split/leakage")
async def simulate_leakage(req: SplitCompareRequest):
    result = split_engine.simulate_data_leakage(
        test_size=req.test_size,
        estimator=req.estimator,
    )
    return JSONResponse(content=result)


@app.post("/api/split/bias-variance")
async def bias_variance(req: BiasVarianceRequest):
    result = split_engine.bias_variance_sweep(
        max_degree=req.max_degree,
        noise_level=req.noise_level,
    )
    return JSONResponse(content=result)


@app.post("/api/interpret/vif")
async def interpret_vif(req: InterpretVIFRequest):
    try:
        result = interpretation_engine.compute_vif_and_correlations(domain=req.domain)
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/interpret/pdp")
async def interpret_pdp(req: InterpretPDPRequest):
    try:
        result = interpretation_engine.compute_partial_dependence(
            domain=req.domain,
            feature_name=req.feature_name,
            grid_resolution=req.grid_resolution,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8170, reload=True)
