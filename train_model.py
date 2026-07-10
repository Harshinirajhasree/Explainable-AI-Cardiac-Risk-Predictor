import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Risk probability
probs = model.predict_proba(X_test_scaled)[:, 1]

def risk_category(p):
    if p < 0.2:
        return "Very Low"
    elif p < 0.4:
        return "Low"
    elif p < 0.6:
        return "Moderate"
    elif p < 0.8:
        return "High"
    else:
        return "Critical"

print("\nSample Risk Predictions:")
for i in range(5):
    print(f"Risk %: {probs[i]*100:.2f}%  → Category: {risk_category(probs[i])}")

    # Feature importance
importance = model.coef_[0]
features = X.columns

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nTop Clinical Risk Factors:")
print(feature_importance)