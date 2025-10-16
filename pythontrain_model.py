import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("mental_health_digital_behavior_data.csv")

X = df.drop("digital_wellbeing_score", axis=1)
Y = df["digital_wellbeing_score"]

bins = [0, 45, 55, 100]
labels = [0, 1, 2]
Y = pd.cut(Y, bins=bins, labels=labels, include_lowest=True).astype(int)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
print(classification_report(Y_test, Y_pred))

joblib.dump(model, "mental_health_classifier.pkl")
print("Model saved to mental_health_classifier.pkl")