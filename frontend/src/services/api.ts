
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export interface PropertyInput {
  Location: string;
  Property_Type: string;
  Configuration: string;
  Total_Area: number;
  Baths: number;
  Balcony: string;
}

export interface PredictionResponse {
  success: boolean;
  message: string;
  prediction: {
    price_inr: number;
    price_lakh: number;
    price_crore: number;
    formatted_price: string;
  };
  disclaimer: string;
}

export async function predictPropertyPrice(
  property: PropertyInput
): Promise<PredictionResponse> {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(property),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(
      data.detail || "Unable to predict property price."
    );
  }

  return data as PredictionResponse;
}
