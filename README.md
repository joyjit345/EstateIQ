# 🏡 EstateIQ – Kolkata Real Estate Price Predictor

<p align="center">
&#x20; <strong>Machine Learning Powered Real Estate Price Prediction\</strong>
&#x20; <br />
&#x20; Predict estimated property prices across Kolkata using Machine Learning.
</p>

<p align="center">
&#x20;  <a href="[https://estate-iq-pi.vercel.app/](https://estate-iq-pi.vercel.app/)">Live Demo</a> •
&#x20;  <a href="[https://estateiq-backend-pwjl.onrender.com/docs](https://estateiq-backend-pwjl.onrender.com/docs)">API Documentation</a> •
&#x20;  <a href="[https://github.com/joyjit345/EstateIQ](https://github.com/joyjit345/EstateIQ)">GitHub Repository</a>
</p>

---

## 📌 About the Project

**EstateIQ** is a machine learning-based real estate price prediction web application designed to estimate residential property prices in Kolkata, India.

The application uses an optimized **XGBoost Regression model** trained on real estate listing data to generate estimated property prices based on different property characteristics.

Users can enter property details such as location, property type, configuration, total area, number of bathrooms, and balcony availability to receive an estimated price instantly.

The project combines Machine Learning, Python, FastAPI, React, and TypeScript to deliver a complete end-to-end ML application.

## ✨ Features

- 🏠 **Property Price Prediction** – Estimate residential property prices using a trained ML model.
- 📍 **Location-Based Prediction** – Supports property locations across Kolkata and nearby areas represented in the dataset.
- 📊 **XGBoost Regression** – Uses an optimized gradient boosting model.
- ⚡ **FastAPI Backend** – Provides a REST API for real-time predictions.
- 🎨 **Modern React Interface** – Responsive frontend built using React and TypeScript.
- 🔄 **Frontend–Backend Integration** – Connects the web application with the deployed ML prediction API.
- ☁️ **Cloud Deployment** – Frontend hosted on Vercel and backend hosted on Render.

## 🛠️ Tech Stack

| Category             | Technologies          |
| -------------------- | --------------------- |
| Programming Language | Python                |
| Machine Learning     | Scikit-learn, XGBoost |
| Data Processing      | Pandas, NumPy         |
| Model Serialization  | Joblib                |
| Backend              | FastAPI               |
| API Server           | Uvicorn               |
| Frontend             | React, TypeScript     |
| Build Tool           | Vite                  |
| Styling              | CSS                   |
| Version Control      | Git, GitHub           |
| Frontend Deployment  | Vercel                |
| Backend Deployment   | Render                |

## 🧠 Machine Learning Workflow

The project follows an end-to-end machine learning pipeline.

1. **Data Collection** – Collect and prepare Kolkata real estate listing data.
2. **Data Preprocessing** – Inspect missing values, data types, and inconsistent records.
3. **Exploratory Data Analysis** – Understand property prices, area, location, and other feature relationships.
4. **Feature Engineering** – Prepare numerical and categorical features for model training.
5. **Model Training** – Train regression models to predict property prices.
6. **Hyperparameter Tuning** – Optimize the XGBoost model using cross-validation.
7. **Model Evaluation** – Evaluate performance using MAE, RMSE, and R².
8. **Model Serialization** – Save the trained model using Joblib.
9. **API Development** – Integrate the trained model with FastAPI.
10. **Frontend Integration** – Connect the React application to the prediction API.
11. **Deployment** – Deploy the application using Vercel and Render.

## 📊 Dataset & Model

- Dataset size: **1,391 property records**
- Prediction target: Property listing price
- Problem type: Supervised Machine Learning – Regression
- Selected model: **Optimized XGBoost Regressor**

### Input Features

| Feature       | Description                        |
| ------------- | ---------------------------------- |
| Location      | Property location                  |
| Property_Type | Type of property                   |
| Configuration | Property configuration, e.g. 2 BHK |
| Total_Area    | Total property area                |
| Baths         | Number of bathrooms                |
| Balcony       | Balcony availability               |

### Model Evaluation

The tuned XGBoost model was evaluated using two different data-splitting strategies.

| Evaluation Metric | Random Holdout | Unseen-Locality Split |
| ----------------- | -------------: | --------------------: |
| MAE               |    ₹22.10 Lakh |           ₹20.53 Lakh |
| RMSE              |    ₹39.99 Lakh |           ₹35.17 Lakh |
| R² Score          |         0.4767 |                0.3234 |

**Note:** These are experimental evaluation results, not guarantees of prediction accuracy. The model's performance can vary depending on the property location and characteristics. The unseen-locality split provides an additional test of generalization to locations not represented in the training data.

## 🏗️ Project Architecture

```text
EstateIQ/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── src/
│   │   ├── services/
│   │   │   └── api.ts
│   │   └── ...
│   ├── .env.production
│   ├── package.json
│   └── ...
│
├── ml/
│   └── saved_models/
│       ├── final_xgboost_model.joblib
│       ├── final_model_metadata.json
│       └── ...
│
├── dataset/
│
├── notebooks/
│
├── reports/
│
├── requirements.txt
├── .python-version
└── README.md
```



## ☁️ Deployment

EstateIQ is deployed using the following services:

| Component         | Platform | URL                                                                                                |
| ----------------- | -------- | -------------------------------------------------------------------------------------------------- |
| Frontend          | Vercel   | [https://estate-iq-pi.vercel.app](https://estate-iq-pi.vercel.app)                                 |
| Backend           | Render   | [https://estateiq-backend-pwjl.onrender.com](https://estateiq-backend-pwjl.onrender.com)           |
| API Documentation | Render   | [https://estateiq-backend-pwjl.onrender.com/docs](https://estateiq-backend-pwjl.onrender.com/docs) |
| Source Code       | GitHub   | [https://github.com/joyjit345/EstateIQ](https://github.com/joyjit345/EstateIQ)                     |


## 🚀 Future Improvements

- Expand the dataset with more property listings.
- Improve prediction accuracy and generalization across unseen localities.
- Add interactive property price visualizations.
- Introduce map-based property location selection.
- Add property comparison functionality.
- Explore additional regression algorithms and ensemble techniques.
- Improve model explainability using feature importance and SHAP.

##  Screenshots📷

<img width="1916" height="887" alt="image" src="https://github.com/user-attachments/assets/053a4c83-0b29-4650-ac2e-fa0587c34e75" />
<img width="1912" height="896" alt="image" src="https://github.com/user-attachments/assets/bb1ac732-8d87-4103-9182-12aab532dc7f" />
<img width="1917" height="913" alt="image" src="https://github.com/user-attachments/assets/e9883069-5ffb-4c49-bda6-78efb9ce283c" />




## 👨‍💻 Author

**Joyjit Das**


- GitHub: [@joyjit345](https://github.com/joyjit345)

---

<p align="center">
&#x20; <strong>Built with ❤️ using Machine Learning, Python, FastAPI, React & TypeScript.</strong>
</p>
