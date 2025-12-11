import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import matplotlib.pyplot as plt

#Load dataset
df= pd.read_csv(r'C:\Users\Nishant\Downloads\kdd_test.csv.zip')
df = df.rename(columns={'labels': 'label'})  # Standardizing label name
# 2) Label & cleaning
df = df.rename(columns={'labels': 'label'})
df = df.drop(columns=[c for c in df.columns if df[c].nunique() <= 1])  # drop constants

# --- ADDITION: Multi-class Attack Type Classification ---

# Mapping attack types into categories
def map_attack_type(x):
    x = x.lower()
    if x in ['smurf', 'neptune', 'back', 'teardrop', 'pod']:
        return 'DoS'
    elif x in ['satan', 'ipsweep', 'portsweep', 'nmap']:
        return 'Probe'
    elif x in ['buffer_overflow', 'rootkit', 'perl']:
        return 'U2R'
    elif x in ['guess_passwd', 'ftp_write', 'imap', 'phf']:
        return 'R2L'
    else:
        return 'Normal'

df['attack_category'] = df['label'].astype(str).apply(map_attack_type)

# --- Existing Binary Target ---
df['target'] = (df['attack_category'] != 'Normal').astype(int)

# 4) Features / encoding
X = df.drop(columns=['label', 'target', 'attack_category'])  # keeping binary and multi-class separate
y_binary = df['target']  # For binary classification
y_multi = df['attack_category']  # For multi-class classification

# Encoding categorical variables
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Handle missing/infinite values
X_enc = X_enc.replace([np.inf, -np.inf], np.nan).fillna(0)

# 5) Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train_bin, y_test_bin = train_test_split(
    X_enc, y_binary, test_size=0.25, random_state=42, stratify=y_binary
)
_, _, y_train_multi, y_test_multi = train_test_split(
    X_enc, y_multi, test_size=0.25, random_state=42, stratify=y_multi
)

# 6) Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7) Train models
lr_binary = LogisticRegression(max_iter=1000, solver='liblinear')
rf_binary = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Multi-class Random Forest
rf_multi = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

lr_binary.fit(X_train_scaled, y_train_bin)
rf_binary.fit(X_train_scaled, y_train_bin)
rf_multi.fit(X_train_scaled, y_train_multi)  # multi-class

# 8) Evaluation
print("===== Binary Classification Results =====")
y_pred_lr = lr_binary.predict(X_test_scaled)
y_pred_rf = rf_binary.predict(X_test_scaled)
print("Logistic Regression:\n", classification_report(y_test_bin, y_pred_lr))
print("Random Forest:\n", classification_report(y_test_bin, y_pred_rf))

print("\n===== Multi-Class Attack Category Results =====")
y_pred_multi = rf_multi.predict(X_test_scaled)
print("Random Forest (Multi-Class):\n", classification_report(y_test_multi, y_pred_multi))

# 10) Save artifacts
joblib.dump(lr_binary, 'logistic_model_binary.joblib')
joblib.dump(rf_binary, 'rf_model_binary.joblib')
joblib.dump(rf_multi, 'rf_model_multi_class.joblib')  # New
joblib.dump(scaler, 'scaler.joblib')
plt.savefig('roc_curve.png')

print("Models and scaler saved successfully.")
