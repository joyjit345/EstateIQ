
import {
  Building2,
  BrainCircuit,
  ChartNoAxesCombined,
  ShieldCheck,
  MapPin,
  ArrowUpRight,
  Sparkles,
  Activity,
  Home,
  Database,
} from "lucide-react";

import PredictionForm from "./components/PredictionForm";
import "./App.css";

function App() {
  return (
    <div className="app">

      {/* Background Effects */}
      <div className="background-glow glow-one"></div>
      <div className="background-glow glow-two"></div>

      {/* Navigation */}
      <header className="navbar">
        <div className="nav-container">

          <a href="#" className="brand">
            <div className="brand-icon">
              <Building2 size={25} />
            </div>

            <div className="brand-text">
              <h1>Estate<span>IQ</span></h1>
              <span>SMART PROPERTY ESTIMATOR</span>
            </div>
          </a>

          <nav className="nav-links">
            <a href="#home">Home</a>
            <a href="#predict">Price Predictor</a>
            <a href="#features">Features</a>
          </nav>

          <div className="nav-badge">
            <span className="status-dot"></span>
            <span>AI MODEL ACTIVE</span>
          </div>

        </div>
      </header>

      <main>

        {/* Hero Section */}
        <section className="hero" id="home">

          <div className="hero-content">

            <div className="hero-tag">
              <Sparkles size={16} />
              INTELLIGENCE MEETS REAL ESTATE
            </div>

            <h2>
              Discover the Value of
              <span className="gradient-text">
                {" "}Your Property.
              </span>
            </h2>

            <p className="hero-description">
              Make smarter property decisions with machine
              learning. Get estimated residential property
              listing prices using our XGBoost-powered
              prediction engine.
            </p>

            <div className="hero-location">
              <MapPin size={17} />
              KOLKATA, WEST BENGAL
            </div>

            <div className="hero-actions">
              <a href="#predict" className="hero-button">
                Explore Price Predictor
                <ArrowUpRight size={18} />
              </a>

              <div className="hero-model-status">
                <Activity size={16} />
                <span>Powered by XGBoost</span>
              </div>
            </div>

            {/* Quick Highlights */}
            <div className="hero-highlights">

              <div className="highlight-item">
                <div className="highlight-icon">
                  <Database size={19} />
                </div>
                <div>
                  <strong>1,391</strong>
                  <span>Training Records</span>
                </div>
              </div>

              <div className="highlight-divider"></div>

              <div className="highlight-item">
                <div className="highlight-icon">
                  <BrainCircuit size={19} />
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>ML Algorithm</span>
                </div>
              </div>

              <div className="highlight-divider"></div>

              <div className="highlight-item">
                <div className="highlight-icon">
                  <Home size={19} />
                </div>
                <div>
                  <strong>3 Types</strong>
                  <span>Property Categories</span>
                </div>
              </div>

            </div>

          </div>

          {/* Hero Visual */}
          <div className="hero-visual">

            <div className="hero-orbit orbit-one"></div>
            <div className="hero-orbit orbit-two"></div>

            <div className="visual-card">

              <div className="visual-card-top">
                <span className="visual-status">
                  <span className="status-dot"></span>
                  ESTATEIQ INTELLIGENCE
                </span>

                <Sparkles size={19} />
              </div>

              <div className="visual-building">
                <Building2 size={112} strokeWidth={1.1} />
              </div>

              <div className="visual-caption">
                <span>THE FUTURE OF PROPERTY ESTIMATION</span>
                <strong>Made Smarter.</strong>
                <p>
                  Data-driven insights for smarter decisions.
                </p>
              </div>

              <div className="visual-card-bottom">
                <span>
                  <Activity size={15} />
                  Machine Learning Engine
                </span>
                <span className="visual-live">READY</span>
              </div>

            </div>

            <div className="floating-card floating-card-top">
              <div className="floating-icon">
                <ChartNoAxesCombined size={20} />
              </div>
              <div>
                <strong>Smart Analytics</strong>
                <span>Data-driven predictions</span>
              </div>
            </div>

            <div className="floating-card floating-card-bottom">
              <div className="floating-icon">
                <ShieldCheck size={20} />
              </div>
              <div>
                <strong>Instant Estimates</strong>
                <span>FastAPI powered</span>
              </div>
            </div>

          </div>

        </section>

        {/* Prediction Form */}
        <section id="predict" className="predict-wrapper">
          <div className="section-overline">
            <span className="section-line"></span>
            PROPERTY PRICE INTELLIGENCE
            <span className="section-line"></span>
          </div>

          <PredictionForm />
        </section>

        {/* Features */}
        <section className="features-section" id="features">

          <div className="features-heading">
            <span className="eyebrow">
              <Sparkles size={16} />
              WHY ESTATEIQ
            </span>

            <h2>
              Smarter Insights.
              <span className="gradient-text"> Better Decisions.</span>
            </h2>

            <p>
              Technology that transforms property details
              into meaningful price estimates.
            </p>
          </div>

          <div className="features">

            <div className="feature-card">
              <div className="feature-top">
                <div className="feature-icon">
                  <BrainCircuit size={25} />
                </div>
                <span className="feature-number">01</span>
              </div>

              <h3>AI Powered</h3>

              <p>
                Uses a trained XGBoost regression model
                to estimate residential property listing prices.
              </p>

              <div className="feature-link">
                Intelligent prediction
                <ArrowUpRight size={16} />
              </div>
            </div>

            <div className="feature-card">
              <div className="feature-top">
                <div className="feature-icon">
                  <ChartNoAxesCombined size={25} />
                </div>
                <span className="feature-number">02</span>
              </div>

              <h3>Data Driven</h3>

              <p>
                Learns patterns from property features
                and historical listing data.
              </p>

              <div className="feature-link">
                Meaningful insights
                <ArrowUpRight size={16} />
              </div>
            </div>

            <div className="feature-card">
              <div className="feature-top">
                <div className="feature-icon">
                  <ShieldCheck size={25} />
                </div>
                <span className="feature-number">03</span>
              </div>

              <h3>Instant Results</h3>

              <p>
                Get an estimated listing price through
                our connected FastAPI prediction backend.
              </p>

              <div className="feature-link">
                Fast predictions
                <ArrowUpRight size={16} />
              </div>
            </div>

          </div>

        </section>

        {/* Disclaimer */}
        <section className="disclaimer-banner">
          <div className="disclaimer-icon">
            <ShieldCheck size={22} />
          </div>

          <div>
            <strong>A smarter starting point, not a final valuation.</strong>
            <p>
              EstateIQ provides machine-learning-based estimates
              from historical listing data. Actual property prices
              may vary depending on market conditions and property details.
            </p>
          </div>
        </section>

      </main>

      {/* Footer */}
      <footer className="footer">

        <div className="footer-main">

          <div className="footer-brand">
            <div className="brand-icon">
              <Building2 size={22} />
            </div>

            <div>
              <h3>Estate<span>IQ</span></h3>
              <p>Smarter property insights.</p>
            </div>
          </div>

          <p className="footer-description">
            Bringing machine learning into residential
            property price estimation.
          </p>

        </div>

        <div className="footer-bottom">
          <p>
            © 2026 EstateIQ. Kolkata Real Estate Price Prediction.
          </p>

          <span>
            Built with React, FastAPI & XGBoost
          </span>
        </div>

      </footer>

    </div>
  );
}

export default App;
