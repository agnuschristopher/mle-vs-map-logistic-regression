from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

mle = LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000)
mle.fit(X_train, y_train)

l1 = LogisticRegression(penalty='l1',solver='liblinear',max_iter=1000)
l1.fit(X_train, y_train)

l2 = LogisticRegression(penalty='l2',solver='liblinear', max_iter=1000)
l2.fit(X_train, y_train)

mle_pred = mle.predict(X_test)
l1_pred = l1.predict(X_test)
l2_pred = l2.predict(X_test)

mle_acc = accuracy_score(y_test, mle_pred)
l1_acc = accuracy_score(y_test, l1_pred)
l2_acc = accuracy_score(y_test, l2_pred)
print("MLE Accuracy :", mle_acc)
print("L1 Accuracy  :", l1_acc)
print("L2 Accuracy  :", l2_acc)

coef = pd.DataFrame({"Feature": data.feature_names,"MLE": mle.coef_[0],"L1": l1.coef_[0],"L2": l2.coef_[0]})
print("\nCoefficients:")
print(coef)
plt.figure(figsize=(6,5))
models = ['MLE', 'MAP (L1)', 'MAP (L2)']
accuracies = [mle_acc, l1_acc, l2_acc]
bars = plt.bar(models,accuracies,color=['skyblue', 'orange', 'green'])
plt.ylim(0.8, 1.0)
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison of Logistic Regression")
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2,bar.get_height() + 0.003,f"{bar.get_height():.3f}",ha='center')
plt.show()

plt.figure(figsize=(16,7))
x = np.arange(len(data.feature_names))
width = 0.25
plt.bar(x - width, mle.coef_[0], width, label='MLE')
plt.bar(x, l1.coef_[0], width, label='MAP (L1)')
plt.bar(x + width, l2.coef_[0], width, label='MAP (L2)')
plt.xticks(x,data.feature_names,rotation=90)
plt.ylabel("Coefficient Value")
plt.xlabel("Features")
plt.title("Coefficient Comparison (MLE vs MAP)")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,6))
plt.plot(data.feature_names,np.abs(mle.coef_[0]),marker='o',label='MLE')
plt.plot(data.feature_names,np.abs(l1.coef_[0]),marker='s',label='MAP (L1)')
plt.plot(data.feature_names, np.abs(l2.coef_[0]),marker='^',label='MAP (L2)')
plt.xticks(rotation=90)
plt.ylabel("Absolute Coefficient")
plt.title("Absolute Coefficient Magnitudes")
plt.legend()
plt.tight_layout()
plt.show()