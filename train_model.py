import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

X = np.random.randn(200, 13)
y = np.array([1]*100 + [0]*100)

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained!")
