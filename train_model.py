"""
Heart Disease Prediction - Model Training Script
Trains multiple ML models and saves the best one
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import pickle
import os

# ─── Generate realistic Heart Disease Dataset ───────────────────────────────
np.random.seed(42)
n = 1000

age        = np.random.randint(29, 77, n)
sex        = np.random.randint(0, 2, n)            # 0=F, 1=M
cp         = np.random.randint(0, 4, n)            # chest pain type 0-3
trestbps   = np.random.randint(94, 200, n)         # resting BP
chol       = np.random.randint(126, 564, n)        # cholesterol
fbs        = (np.random.rand(n) > 0.85).astype(int)  # fasting blood sugar >120
restecg    = np.random.randint(0, 3, n)            # resting ECG
thalach    = np.random.randint(71, 202, n)         # max heart rate
exang      = (np.random.rand(n) > 0.68).astype(int)  # exercise-induced angina
oldpeak    = np.round(np.random.uniform(0, 6.2, n), 1)
slope      = np.random.randint(0, 3, n)
ca         = np.random.randint(0, 4, n)            # # major vessels
thal       = np.random.randint(0, 3, n)            # 0=normal,1=fixed,2=reversible

# Realistic target: higher risk with age, male sex, cp, exang, high oldpeak
risk_score = (
    0.04 * (age - 29) +
    0.3  * sex +
    0.2  * cp +
    0.002 * (trestbps - 94) +
    0.001 * (chol - 126) +
    0.3  * exang +
    0.2  * oldpeak +
    0.15 * ca +
    0.15 * thal -
    0.002 * (thalach - 71)
)
prob = 1 / (1 + np.exp(-risk_score + 1.5))
target = (np.random.rand(n) < prob).astype(int)

df = pd.DataFrame({
    'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
    'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
    'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca,
    'thal': thal, 'target': target
})

# ─── Save CSV in current directory ──────────────────────────────────────────
df.to_csv('heart.csv', index=False)
print(f"Dataset: {df.shape}, Target balance: {df.target.value_counts().to_dict()}")

# ─── Train / Test Split ──────────────────────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─── Train Multiple Models ───────────────────────────────────────────────────
models = {
    'Random Forest':         RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting':     GradientBoostingClassifier(n_estimators=150, random_state=42),
    'Logistic Regression':   LogisticRegression(max_iter=1000, random_state=42),
    'SVM':                   SVC(probability=True, kernel='rbf', random_state=42),
}

results = {}
for name, model in models.items():
    Xtr = X_train_sc if name in ('Logistic Regression', 'SVM') else X_train
    Xte = X_test_sc  if name in ('Logistic Regression', 'SVM') else X_test
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    acc   = accuracy_score(y_test, preds)
    auc   = roc_auc_score(y_test, proba)
    cv    = cross_val_score(model, Xtr, y_train, cv=5, scoring='accuracy').mean()
    results[name] = {'model': model, 'accuracy': acc, 'auc': auc, 'cv': cv,
                     'preds': preds, 'proba': proba,
                     'scaled': name in ('Logistic Regression', 'SVM')}
    print(f"{name:25s} | Acc={acc:.4f} | AUC={auc:.4f} | CV={cv:.4f}")

# ─── Pick Best Model (by AUC) ────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['auc'])
best      = results[best_name]
print(f"\nBest model: {best_name}")

# ─── Save Artifacts ──────────────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)

with open('models/model.pkl',   'wb') as f: pickle.dump(best['model'],  f)
with open('models/scaler.pkl',  'wb') as f: pickle.dump(scaler, f)
with open('models/results.pkl', 'wb') as f: pickle.dump(results, f)
with open('models/meta.pkl',    'wb') as f:
    pickle.dump({'best_name': best_name,
                 'feature_names': list(X.columns),
                 'needs_scaling': best['scaled']}, f)

print("Models saved to models/")