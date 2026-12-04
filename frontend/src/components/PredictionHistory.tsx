
import { useEffect, useState } from "react";
import {
  Clock,
  Trash2,
  History,
  MapPin,
  Home,
  Ruler,
} from "lucide-react";

export interface HistoryItem {
  id: string;
  Location: string;
  Property_Type: string;
  Configuration: string;
  Total_Area: number;
  Baths: number;
  Balcony: string;
  price_inr: number;
  formatted_price: string;
  created_at: string;
}

interface PredictionHistoryProps {
  refreshTrigger: number;
}

function PredictionHistory({
  refreshTrigger,
}: PredictionHistoryProps) {
  const [history, setHistory] = useState<HistoryItem[]>([]);

  // Load saved prediction history
  useEffect(() => {
    const savedHistory = localStorage.getItem(
      "estateiq_prediction_history"
    );

    if (savedHistory) {
      try {
        setHistory(JSON.parse(savedHistory));
      } catch {
        setHistory([]);
      }
    }
  }, [refreshTrigger]);

  // Delete a single history item
  const deleteItem = (id: string) => {
    const updatedHistory = history.filter(
      (item) => item.id !== id
    );

    setHistory(updatedHistory);

    localStorage.setItem(
      "estateiq_prediction_history",
      JSON.stringify(updatedHistory)
    );
  };

  // Clear complete history
  const clearHistory = () => {
    const confirmed = window.confirm(
      "Are you sure you want to clear all prediction history?"
    );

    if (!confirmed) return;

    setHistory([]);

    localStorage.removeItem(
      "estateiq_prediction_history"
    );
  };

  return (
    <section className="history-section">

      <div className="history-heading">
        <div>
          <span className="eyebrow">
            <History size={16} />
            YOUR ACTIVITY
          </span>

          <h2>Prediction History</h2>

          <p>
            Review your previously estimated property prices.
          </p>
        </div>

        {history.length > 0 && (
          <button
            className="clear-history-button"
            onClick={clearHistory}
          >
            <Trash2 size={16} />
            Clear All
          </button>
        )}
      </div>

      {history.length === 0 ? (
        <div className="empty-history">
          <Clock size={40} />

          <h3>No predictions yet</h3>

          <p>
            Your property price predictions will appear here.
          </p>
        </div>
      ) : (
        <div className="history-list">

          {history.map((item) => (
            <div className="history-card" key={item.id}>

              <div className="history-main">

                <div className="history-property-icon">
                  <Home size={23} />
                </div>

                <div className="history-property-details">

                  <h3>{item.Location}</h3>

                  <span>
                    {item.Property_Type} · {item.Configuration}
                  </span>

                  <div className="history-meta">
                    <span>
                      <Ruler size={13} />
                      {item.Total_Area} sq. ft.
                    </span>

                    <span>
                      <MapPin size={13} />
                      {item.Balcony === "Yes"
                        ? "Balcony"
                        : "No Balcony"}
                    </span>
                  </div>

                  <small>
                    {new Date(item.created_at).toLocaleString()}
                  </small>

                </div>

              </div>

              <div className="history-price">
                <strong>{item.formatted_price}</strong>

                <button
                  className="delete-history-button"
                  onClick={() => deleteItem(item.id)}
                  aria-label="Delete prediction"
                  title="Delete prediction"
                >
                  <Trash2 size={17} />
                </button>
              </div>

            </div>
          ))}

        </div>
      )}

      <div className="history-count">
        Total predictions: <strong>{history.length}</strong>
      </div>

    </section>
  );
}

export default PredictionHistory;
