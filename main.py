# =========================
# 1. Import libraries
# =========================
import numpy as np
import pandas as pd

# =========================
# 2. Import datasets
# =========================
orders = pd.read_csv("dataset/olist_orders_dataset.csv")
payments = pd.read_csv("dataset/olist_order_payments_dataset.csv")

# =========================
# 3. Merge datasets
# =========================
dataset = pd.merge(orders, payments, on='order_id')

# =========================
# 4. Drop unnecessary columns
# =========================
dataset = dataset.drop([
    'order_id',
    'customer_id',
    'order_purchase_timestamp',
    'order_approved_at',
    'order_delivered_carrier_date',
    'order_delivered_customer_date',
    'order_estimated_delivery_date'
], axis=1)

# =========================
# 5. Define X and y
# =========================
y = dataset['order_status']
X = dataset.drop(['order_status'], axis=1).values
print(X)

# =========================
# 6. Encode target variable
# =========================
from sklearn.preprocessing import LabelEncoder

le_y = LabelEncoder()
y = le_y.fit_transform(y)

# =========================
# 7. Handle missing values
# =========================
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='most_frequent')
X = imputer.fit_transform(X)

# =========================
# 8. Encode categorical feature (payment_type)
# =========================
from sklearn.preprocessing import LabelEncoder

le_X = LabelEncoder()
X[:, 1] = le_X.fit_transform(X[:, 1])  # payment_type column

# =========================
# 9. Split dataset
# =========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# =========================
# 10. Feature Scaling
# =========================
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# =========================
# 11. Train model (Logistic Regression)
# =========================
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

# =========================
# 12. Predict
# =========================
y_pred = model.predict(X_test)

# =========================
# 13. Evaluate
# =========================
from sklearn.metrics import accuracy_score, confusion_matrix

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
