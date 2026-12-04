
from pathlib import Path
import json

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "ml"
    / "saved_models"
    / "final_xgboost_model.joblib"
)

METADATA_PATH = (
    BASE_DIR
    / "ml"
    / "saved_models"
    / "final_model_metadata.json"
)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Trained XGBoost model loaded successfully!")


# --------------------------------------------------
# 3. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Kolkata Real Estate Price Prediction API",
    description=(
        "Predict estimated residential property "
        "listing prices in Kolkata and surrounding areas."
    ),
    version="1.0.0",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False
    }
)


# --------------------------------------------------
# 4. CONFIGURE CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://estate-iq-pi.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 5. DEFINE INPUT VALIDATION MODEL
# --------------------------------------------------

class PropertyInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Location: str = Field(
        min_length=2,
        max_length=200,
        description="Property locality or address"
    )

    Property_Type: str = Field(
        min_length=2,
        max_length=50,
        description="Flat, Independent House or Villa"
    )

    Configuration: str = Field(
        min_length=2,
        max_length=30,
        description="Property configuration, e.g. 2 BHK"
    )

    Total_Area: float = Field(
        gt=0,
        le=100000,
        description="Property area in square feet"
    )

    Baths: float = Field(
        ge=0,
        le=30,
        description="Number of bathrooms"
    )

    Balcony: str = Field(
        min_length=2,
        max_length=20,
        description="Balcony availability"
    )


# --------------------------------------------------
# 6. DEFINE ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": (
            "Welcome to Kolkata Real Estate "
            "Price Prediction API"
        ),
        "status": "Running",
        "docs": "/docs"
    }


# --------------------------------------------------
# 7. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# 8. MODEL INFORMATION ENDPOINT
# --------------------------------------------------

@app.get("/model-info")
def model_info():

    if not METADATA_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Model metadata file not found"
        )

    try:
        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        return metadata

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Model metadata contains invalid JSON"
        )


# --------------------------------------------------
# 9. PRICE PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_price(property_data: PropertyInput):

    try:

        # Prepare input data
        input_data = pd.DataFrame([
            {
                "Location": property_data.Location.strip(),
                "Property_Type": property_data.Property_Type.strip(),
                "Configuration": property_data.Configuration.strip(),
                "Total_Area": property_data.Total_Area,
                "Baths": property_data.Baths,
                "Balcony": property_data.Balcony.strip().capitalize()
            }
        ])

        # Generate prediction
        prediction = float(
            model.predict(input_data)[0]
        )

        # Validate prediction
        if not pd.notna(prediction) or prediction <= 0:
            raise ValueError(
                "Model returned an invalid prediction"
            )

        # Convert INR into lakh and crore
        price_lakh = prediction / 100000
        price_crore = prediction / 10000000

        # Format predicted price
        if prediction >= 10000000:

            formatted_price = (
                f"₹{price_crore:.2f} Crore"
            )

        else:

            formatted_price = (
                f"₹{price_lakh:.2f} Lakh"
            )

        # Return prediction response
        return {
            "success": True,

            "message": (
                "Property price predicted successfully"
            ),

            "prediction": {
                "price_inr": round(prediction, 2),
                "price_lakh": round(price_lakh, 2),
                "price_crore": round(price_crore, 4),
                "formatted_price": formatted_price
            },

            "disclaimer": (
                "This is an estimated listing price, "
                "not a guaranteed market valuation."
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
