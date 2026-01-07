import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN

import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model

# Load data
df = pd.read_csv("fraud_detection_dataset.csv")

X = df.drop(columns=["Debtor_ID", "Is_Anomaly"])
y = df["Is_Anomaly"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- Isolation Forest ----------------
iso_forest = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42
)
if_pred = iso_forest.fit_predict(X_scaled)
if_anomaly = (if_pred == -1).astype(int)

# ---------------- Autoencoder ----------------
input_dim = X_scaled.shape[1]
input_layer = Input(shape=(input_dim,))
encoded = Dense(32, activation="relu")(input_layer)
encoded = Dense(16, activation="relu")(encoded)
decoded = Dense(32, activation="relu")(encoded)
output_layer = Dense(input_dim)(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer="adam", loss="mse")

X_train = X_scaled[y == 0]
autoencoder.fit(X_train, X_train, epochs=40, batch_size=64, verbose=0)

reconstructions = autoencoder.predict(X_scaled)
mse = np.mean(np.square(X_scaled - reconstructions), axis=1)
threshold = np.percentile(mse, 95)
ae_anomaly = (mse > threshold).astype(int)

# ---------------- DBSCAN ----------------
dbscan = DBSCAN(eps=1.2, min_samples=10)
db_labels = dbscan.fit_predict(X_scaled)
db_anomaly = (db_labels == -1).astype(int)

# ---------------- Ensemble ----------------
final_anomaly = (
    if_anomaly + ae_anomaly + db_anomaly >= 2
).astype(int)

# Save models
joblib.dump(iso_forest, "model_fraud.pkl")
joblib.dump(scaler, "scaler.pkl")
autoencoder.save("autoencoder.h5")

print("✅ Fraud detection models saved")

