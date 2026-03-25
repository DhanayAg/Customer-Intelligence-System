import pandas as pd
import numpy as np
import pickle

# =========================
# 1. Load Dataset
# =========================
df = pd.read_excel("data/Online Retail.xlsx")

# =========================
# 2. Data Preprocessing
# =========================

# Remove missing CustomerID
df = df.dropna(subset=['CustomerID'])

# Convert CustomerID to int
df['CustomerID'] = df['CustomerID'].astype(int)

# Create TotalPrice
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# Convert InvoiceDate to datetime
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# =========================
# 3. Create RFM Features
# =========================

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (df['InvoiceDate'].max() - x.max()).days,
    'InvoiceNo': 'count',
    'TotalPrice': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# Remove negative or zero monetary values (optional but safe)
rfm = rfm[rfm['Monetary'] > 0]

# =========================
# 4. Prepare Data
# =========================

X = rfm[['Recency', 'Frequency']]
y = np.log1p(rfm['Monetary'])

# =========================
# 5. Train-Test Split
# =========================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. Feature Scaling
# =========================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 7. Train KMeans (Segmentation)
# =========================

from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_train_scaled)

# =========================
# 8. Train Neural Network (MLP)
# =========================

from sklearn.neural_network import MLPRegressor

mlp = MLPRegressor(
    hidden_layer_sizes=(32, 32),
    max_iter=500,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

# =========================
# 9. Evaluate Model
# =========================

from sklearn.metrics import r2_score

y_pred = mlp.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)

print(f"MLP R2 Score: {r2:.4f}")

# =========================
# 10. Save Models
# =========================

pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(kmeans, open('kmeans.pkl', 'wb'))
pickle.dump(mlp, open('mlp_model.pkl', 'wb'))

print("✅ Models saved successfully!")