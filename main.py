from sklearn.model_selection import train_test_split
import numpy as np

from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.model import train_models
from src.evaluate import evaluate_model
from src.visualize import heatmap, price_distribution, prediction_plot, feature_scatter, pairplot

# ---------------------------
# 1. LOAD DATA (VERY IMPORTANT)
# ---------------------------
df = load_data()   # ✅ FIX: define df first
print(df.head())

# ---------------------------
# 2. VISUALIZATION
# ---------------------------
heatmap(df)
price_distribution(df)
feature_scatter(df)
pairplot(df)

# ---------------------------
# 3. PREPROCESS
# ---------------------------
X, y = preprocess_data(df)

# ---------------------------
# 4. TRAIN TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. TRAIN MODEL
# ---------------------------
lr, rf = train_models(X_train, y_train)

# ---------------------------
# 6. PREDICT
# ---------------------------
rf_pred = rf.predict(X_test)

# ---------------------------
# 7. EVALUATE
# ---------------------------
evaluate_model(y_test, rf_pred, "Random Forest")

# ---------------------------
# 8. VISUALIZE PREDICTION
# ---------------------------
prediction_plot(y_test, rf_pred)

# ---------------------------
# 9. SAMPLE PREDICTION
# ---------------------------
sample = np.array([[2000, 3, 2, 10, 1]])
print("Predicted Price:", rf.predict(sample)[0])