import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

np.random.seed(42)
n = 100

data = pd.DataFrame({
    "bedrooms": np.random.randint(1, 5, n),                       # 1–4 bedrooms
    "sqft": np.random.randint(600, 3500, n),                      # house size
    "location_score": np.random.randint(1, 10, n),                # 1–10 scale
    "room_condition": np.random.randint(1, 5, n),                 # extra feature
    "flooring_type": np.random.randint(1, 4, n)                   # extra feature
})


data["price"] = (
    data["bedrooms"] * 50000
    + data["sqft"] * 150
    + data["location_score"] * 20000
    + np.random.normal(0, 20000, n)  
)

X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_full = LinearRegression()
model_full.fit(X_train, y_train)
pred_full = model_full.predict(X_test)
mse_full = mean_squared_error(y_test, pred_full)
print("MSE with all features:", round(mse_full, 2))

pca = PCA(n_components=2)        # reduce 5 features → 2 components
X_pca = pca.fit_transform(X)

Xp_train, Xp_test, yp_train, yp_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

model_pca = LinearRegression()
model_pca.fit(Xp_train, yp_train)
pred_pca = model_pca.predict(Xp_test)
mse_pca = mean_squared_error(yp_test, pred_pca)
print("MSE with PCA (2 components):", round(mse_pca, 2))


plt.figure(figsize=(6,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap="coolwarm", s=50, edgecolor="k")
plt.colorbar(label="House Price")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("House Prices after PCA (5 features → 2 components)")
plt.show()