
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.metrics import classification_report, accuracy_score
df = pd.read_csv(r"data/soil_fertility.csv")


FEATURES = ["N","P","K","pH","EC","OC","S","Zn","Fe","Cu","Mn","B"]
X = df[FEATURES]
y = df["Fertility"]


le = LabelEncoder()
y_encoded = le.fit_transform(y)


imputer = SimpleImputer(strategy="mean")
X_imp = imputer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_imp, y_encoded, test_size=0.4, random_state=42)


model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)



joblib.dump({
    "model": model,
    "imputer": imputer,
    "encoder": le,
    "features": FEATURES
}, "fertility_model.joblib")
preds = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))
print("Model saved as 'fertility_model.joblib'")
