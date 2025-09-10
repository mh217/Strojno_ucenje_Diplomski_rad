import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report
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


model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)), 
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(4, activation='softmax')
])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=150, batch_size=64, verbose=1, validation_split=0.1, callbacks=[early_stop])

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f'Gubitak: {loss}')
print(f'Točnost: {accuracy}')

cm = metrics.confusion_matrix(y_test, y_pred)
labels = np.unique(np.concatenate((y_test, y_pred))) 
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
cm_display.plot(cmap='Blues')
plt.title("Matrica zabune")
plt.grid(False)
plt.show()

print("Izvješće o klasifikaciji:\n", classification_report(y_test, y_pred))

convert = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = convert.convert()

with open('anxietyModel.tflite', 'wb') as f:
    f.write(tflite_model)

