import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample financial data
data = {
    'Income': [50000, 20000, 30000, 80000, 100000, 25000, 70000, 40000],
    'Debt': [10000, 15000, 12000, 2000, 5000, 18000, 3000, 10000],
    'CreditScore': [1,0,0,1,1,0,1,1]
}

# Create dataframe
df = pd.DataFrame(data)

# Input and output
X = df[['Income', 'Debt']]
y = df['CreditScore']

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

# Create model
model = LogisticRegression()

# Train model
model.fit(x_train, y_train)

# Predict
prediction = model.predict(x_test)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("Credit Scoring Accuracy:", accuracy)

# Test new customer
customer = np.array([[60000, 5000]])

result = model.predict(customer)

if result[0] == 1:
    print("Good Credit Score")
else:
    print("Bad Credit Score")