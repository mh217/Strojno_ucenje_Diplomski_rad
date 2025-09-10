import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error


data = pd.read_csv('StudentPerformanceFactors.csv').dropna()
data = data.drop_duplicates()

data['Parental_Involvement_encoded'] = LabelEncoder().fit_transform(data['Parental_Involvement'])
data['Access_to_Resources_encoded'] = LabelEncoder().fit_transform(data['Access_to_Resources'])
data['Extracurricular_Activities_encoded'] = LabelEncoder().fit_transform(data['Extracurricular_Activities'])
data['Motivation_Level_encoded'] = LabelEncoder().fit_transform(data['Motivation_Level'])
data['Internet_Access_encoded'] = LabelEncoder().fit_transform(data['Internet_Access'])
data['Teacher_Quality_encoded'] = LabelEncoder().fit_transform(data['Teacher_Quality'])
data['Peer_Influence_encoded'] = LabelEncoder().fit_transform(data['Peer_Influence'])
data['Learning_Disabilities_encoded'] = LabelEncoder().fit_transform(data['Learning_Disabilities'])
data['Distance_from_Home_encoded'] = LabelEncoder().fit_transform(data['Distance_from_Home'])
data['Gender_encoded'] = LabelEncoder().fit_transform(data['Gender'])

feature_columns = [
    'Hours_Studied',
    'Attendance',
    'Parental_Involvement_encoded',
    'Access_to_Resources_encoded',
    'Extracurricular_Activities_encoded',
    'Sleep_Hours',
    'Previous_Scores',
    'Motivation_Level_encoded',
    'Internet_Access_encoded',
    'Tutoring_Sessions',
    'Teacher_Quality_encoded',
    'Peer_Influence_encoded',
    'Physical_Activity',
    'Learning_Disabilities_encoded',
    'Distance_from_Home_encoded',
    'Gender_encoded'
]


X = data[feature_columns].values
y = data['Exam_Score'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'), 
    Dense(1, activation = 'linear')
])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
model.fit(X_train, y_train, epochs = 200, batch_size=64, verbose = 1, validation_split = 0.1, callbacks=[early_stop])


y_pred = model.predict(X_test).flatten() 

print('Neuronska mreza')
#Mean Squared Error/Srednja kvadratna pogreška
mse = mean_squared_error(y_test, y_pred)
print(f'Srednja kvadratna pogreska (MSE): {mse:.4f}')

#Mean Absolute Error/Srednja apsolutna vrijednost 
mae = mean_absolute_error(y_test, y_pred)
print(f'Srednja apsolutna pogreska (MAE): {mae:.4f}')

convert = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = convert.convert()

with open('studentPerformanse_model.tflite', 'wb') as f:
    f.write(tflite_model)

