# 🫀 Heart Disease Prediction — ML Project

A machine learning project that predicts the likelihood of heart disease
using clinical diagnostic features, with an interactive Streamlit dashboard.

## 📁 Project Structure

```
heart_disease_app/
├── app.py              ← Main Streamlit application
├── train_model.py      ← Model training script
├── requirements.txt    ← Python dependencies
├── heart.csv           ← Dataset (auto-generated on first train)
├── models/
│   ├── model.pkl       ← Best trained model
│   ├── scaler.pkl      ← Feature scaler
│   ├── results.pkl     ← All model results
│   └── meta.pkl        ← Metadata (feature names, best model)
└── README.md
```

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the models (run once)
```bash
py train_model.py
```

### Step 3 — Launch the Streamlit app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🤖 ML Models
| Model | Type |
|-------|------|
| Random Forest | Ensemble (Bagging) |
| Gradient Boosting | Ensemble (Boosting) |
| Logistic Regression | Linear |
| SVM (RBF) | Kernel-based |

Best model is selected automatically by **AUC-ROC** score.

## 📊 App Features
- **Prediction Tab** — Enter patient data, get instant risk score + gauge
- **Model Evaluation Tab** — Confusion matrix, ROC curves, metrics comparison
- **About Tab** — Dataset description and project info

## ⚕️ Disclaimer
For educational/academic purposes only. Not a substitute for medical advice.
