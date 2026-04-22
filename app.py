from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_iris()
X, y = data.data, data.target

model = DecisionTreeClassifier(max_depth=3)
model.fit(X, y)

y_pred = model.predict(X)
acc = accuracy_score(y, y_pred)

print("Model trained successfully!")
print(f"Accuracy: {acc:.2f}")