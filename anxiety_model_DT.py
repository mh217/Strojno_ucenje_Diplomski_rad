from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics 
from imblearn.over_sampling import SMOTE

data = pd.read_csv('Raw Data.csv').dropna()
data = data.drop_duplicates()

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

depths = range(1, 50)
train_accuracy = []
test_accuracy = []

print("Krosvalidacija")
for depth in depths:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(clf, X_train, y_train, cv=5)
    train_accuracy.append(scores.mean())

plt.figure(figsize=(10, 6))
plt.plot(depths, train_accuracy, marker='o', label="Točnost")
plt.xlabel('Dubina stabla')
plt.ylabel('Točnost')
plt.title('Krosvalidacija')
plt.legend()
plt.grid(True)
plt.show()

dt_model = DecisionTreeClassifier(max_depth=11).fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)

accuracy = dt_model.score(X_test, y_test)
print(f"Točnost: {accuracy:.4f}")

cm = metrics.confusion_matrix(y_test, dt_predictions)
labels = np.unique(np.concatenate((y_test, dt_predictions))) 
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
cm_display.plot(cmap='Blues')
plt.title("Matrica zabune")
plt.grid(False)
plt.show()

print("Izvješće o klasifikaciji:\n", classification_report(y_test, dt_predictions))
