from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split,  cross_val_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics 
from imblearn.over_sampling import SMOTE


data = pd.read_csv('Raw Data.csv').dropna()
data = data.drop_duplicates()

anxiety_counts = data['Anxiety Label'].value_counts()
plt.figure(figsize=(8, 5))
plt.bar(anxiety_counts.index.astype(str), anxiety_counts.values, color='skyblue')
plt.title('Anxiety Label jedinstvene vrijednosti')
plt.xlabel('Anxiety Label')
plt.ylabel('Broj jedinstvenih vrijednosti')
plt.show()


data['Gender_encoded'] = LabelEncoder().fit_transform(data['2. Gender']) 
feature_columns = [
    "Gender_encoded", 
    "1. In a semester, how often you felt nervous, anxious or on edge due to academic pressure? ",
    "2. In a semester, how often have you been unable to stop worrying about your academic affairs? ",
    "3. In a semester, how often have you had trouble relaxing due to academic pressure? ",
    "4. In a semester, how often have you been easily annoyed or irritated because of academic pressure?",
    "5. In a semester, how often have you worried too much about academic affairs? ",
    "6. In a semester, how often have you been so restless due to academic pressure that it is hard to sit still?",
    "7. In a semester, how often have you felt afraid, as if something awful might happen?"
]


target_label_col = ['Anxiety Label']
target_label_encoded = {}

for col in target_label_col:
    le = LabelEncoder()
    data[col + '_enc'] = le.fit_transform(data[col])
    target_label_encoded[col] = le
    print(f"{col} classes: {le.classes_}")
    print(f"Encoded label min/max for {col}: {data[col + '_enc'].min()}/{data[col + '_enc'].max()}")


X = data[feature_columns].values
y = data['Anxiety Label_enc'].values.astype(np.int32)

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

ks = range(1, 100)
cv_accuracy = []

print("Krosvalidacija")
for k in ks:
    clf = KNeighborsClassifier(n_neighbors=k)  
    scores = cross_val_score(clf, X_train, y_train, cv=5)
    cv_accuracy.append(scores.mean())

plt.figure(figsize=(10, 6))
plt.plot(ks, cv_accuracy, marker='o', label="Točnost")
plt.xlabel('Broj najbližih susjeda')
plt.ylabel('Točnost')
plt.title('Krosvalidacija')
plt.legend()
plt.grid(True)
plt.show()

knn_model = KNeighborsClassifier(n_neighbors=3)  
knn_model.fit(X_train, y_train)
knn_predictions = knn_model.predict(X_test)


accuracy = knn_model.score(X_test, y_test)
print(f"Točnost: {accuracy:.4f}")

cm = metrics.confusion_matrix(y_test, knn_predictions)
labels = np.unique(np.concatenate((y_test, knn_predictions))) 
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
cm_display.plot(cmap='Blues')
plt.title("Matrica zabune")
plt.grid(False)
plt.show()

print("Izvješće o klasifikaciji:\n", classification_report(y_test, knn_predictions))
