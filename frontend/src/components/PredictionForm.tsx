
import { useState } from "react";
import {
  MapPin,
  Home,
  Ruler,
  Bath,
  Building2,
  Sparkles,
  Loader2,
} from "lucide-react";

import {
  predictPropertyPrice,
  type PropertyInput,
  type PredictionResponse,
} from "../services/api";

import type { HistoryItem } from "./PredictionHistory";

function PredictionForm() {
  const [formData, setFormData] = useState<PropertyInput>({
    Location: "",
    Property_Type: "Flat",
    Configuration: "2 BHK",
    Total_Area: 1000,
    Baths: 2,
    Balcony: "Yes",
  });

  const [result, setResult] = useState<PredictionResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (
    event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>
  ) => {
    const { name, value } = event.target;

    setFormData((previous) => ({
      ...previous,
      [name]:
        name === "Total_Area" || name === "Baths"
          ? Number(value)
          : value,
    }));
  };

  const handleSubmit = async (
    event: React.FormEvent<HTMLFormElement>
  ) => {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const prediction = await predictPropertyPrice(formData);

      setResult(prediction);

      // Create a new prediction history entry
      const newHistoryItem: HistoryItem = {
        id: crypto.randomUUID(),
        ...formData,
        price_inr: prediction.prediction.price_inr,
        formatted_price: prediction.prediction.formatted_price,
        created_at: new Date().toISOString(),
      };

      // Get existing history from localStorage
      const savedHistory = localStorage.getItem(
        "estateiq_prediction_history"
      );

      const existingHistory: HistoryItem[] = savedHistory
        ? JSON.parse(savedHistory)
        : [];

      // Add newest prediction at the beginning
      const updatedHistory = [
        newHistoryItem,
        ...existingHistory,
      ];

      // Save updated history
      localStorage.setItem(
        "estateiq_prediction_history",
        JSON.stringify(updatedHistory)
      );

      // Notify the history component to refresh
      window.dispatchEvent(
        new Event("estateiq-history-updated")
      );

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="prediction-section">
      <div className="section-heading">
        <span className="eyebrow">
          <Sparkles size={16} />
          AI POWERED ESTIMATION
        </span>

        <h2>Find Your Property's Estimated Price</h2>

        <p>
          Enter your property details and let our trained
          machine learning model estimate its listing price.
        </p>
      </div>

      <div className="prediction-card">
        <form onSubmit={handleSubmit}>
          <div className="form-grid">

            <div className="form-group full-width">
              <label htmlFor="Location">
                <MapPin size={17} />
                Property Location
              </label>

              <input
                id="Location"
                name="Location"
                type="text"
                placeholder="e.g. Jadavpur, Kolkata"
                value={formData.Location}
                onChange={handleChange}
                required
                minLength={2}
                maxLength={200}
              />
            </div>

            <div className="form-group">
              <label htmlFor="Property_Type">
                <Home size={17} />
                Property Type
              </label>

              <select
                id="Property_Type"
                name="Property_Type"
                value={formData.Property_Type}
                onChange={handleChange}
              >
                <option value="Flat">Flat</option>
                <option value="Independent House">
                  Independent House
                </option>
                <option value="Villa">Villa</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor="Configuration">
                <Building2 size={17} />
                Configuration
              </label>

              <select
                id="Configuration"
                name="Configuration"
                value={formData.Configuration}
                onChange={handleChange}
              >
                <option value="1 BHK">1 BHK</option>
                <option value="2 BHK">2 BHK</option>
                <option value="3 BHK">3 BHK</option>
                <option value="4 BHK">4 BHK</option>
                <option value="5 BHK">5 BHK</option>
                <option value="5+ BHK">5+ BHK</option>
                <option value="RK">RK</option>
                <option value="Studio">Studio</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor="Total_Area">
                <Ruler size={17} />
                Total Area (sq. ft.)
              </label>

              <input
                id="Total_Area"
                name="Total_Area"
                type="number"
                min="1"
                max="100000"
                value={formData.Total_Area}
                onChange={handleChange}
                required
              />
            </div>

            <div className="form-group">
              <label htmlFor="Baths">
                <Bath size={17} />
                Bathrooms
              </label>

              <input
                id="Baths"
                name="Baths"
                type="number"
                min="0"
                max="30"
                step="1"
                value={formData.Baths}
                onChange={handleChange}
                required
              />
            </div>

            <div className="form-group full-width">
              <label htmlFor="Balcony">
                Balcony Availability
              </label>

              <select
                id="Balcony"
                name="Balcony"
                value={formData.Balcony}
                onChange={handleChange}
              >
                <option value="Yes">Available</option>
                <option value="No">Not Available</option>
              </select>
            </div>

          </div>

          <button
            className="predict-button"
            type="submit"
            disabled={loading}
          >
            {loading ? (
              <>
                <Loader2 className="spin" size={20} />
                Predicting Price...
              </>
            ) : (
              <>
                <Sparkles size={20} />
                Predict Property Price
              </>
            )}
          </button>
        </form>

        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        {result && (
          <div className="result-card">
            <span className="result-label">
              ESTIMATED PROPERTY PRICE
            </span>

            <h3>
              {result.prediction.formatted_price}
            </h3>

            <div className="result-details">
              <div>
                <span>Price in Lakh</span>
                <strong>
                  ₹{result.prediction.price_lakh.toFixed(2)} L
                </strong>
              </div>

              <div>
                <span>Price in Crore</span>
                <strong>
                  ₹{result.prediction.price_crore.toFixed(4)} Cr
                </strong>
              </div>
            </div>

            <p className="disclaimer">
              {result.disclaimer}
            </p>
          </div>
        )}

      </div>
    </div>
  );
}

export default PredictionForm;
