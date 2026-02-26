import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# -----------------------------
# CONFIG
# -----------------------------
X_PATH = "surprisal_X.npy"
Y_PATH = "surprisal_y.npy"
MODEL_OUT = "models/quality_regressor.joblib"

RANDOM_STATE = 42

# -----------------------------
# LOAD DATA
# -----------------------------
X = np.load(X_PATH)
y = np.load(Y_PATH)

print("Loaded:", X.shape, y.shape)

# -----------------------------
# FEATURE AUGMENTATION
# -----------------------------
# Goldilocks feature: complexity / instability
ratio = X[:, 0] / (X[:, 1] + 1e-6)

X_aug = np.column_stack([
    X,
    ratio
])

print("Augmented features:", X_aug.shape)

# -----------------------------
# TRAIN / VAL SPLIT
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_aug, y,
    test_size=0.15,
    random_state=RANDOM_STATE
)

# -----------------------------
# MODEL
# -----------------------------
model = HistGradientBoostingRegressor(
    loss="absolute_error",   # MAE
    learning_rate=0.05,
    max_depth=6,
    max_iter=400,
    min_samples_leaf=40,
    random_state=RANDOM_STATE
)

# -----------------------------
# TRAIN
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# VALIDATE
# -----------------------------
val_preds = model.predict(X_val)
mae = mean_absolute_error(y_val, val_preds)

print(f"Validation MAE: {mae:.5f}")

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, MODEL_OUT)
print("Saved model to:", MODEL_OUT)
