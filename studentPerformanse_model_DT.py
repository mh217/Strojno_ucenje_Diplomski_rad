import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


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

depths = range(1, 50)
cv_mse = []

print("Krosvalidacija")
for depth in depths:
    clf = DecisionTreeRegressor(max_depth=depth, random_state=42)
    scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
    mse = (-scores.mean())
    cv_mse.append(mse)

plt.figure(figsize=(10, 6))
plt.plot(depths, cv_mse, marker='o', label="Krosvalidacija MSE pogreška")
plt.xlabel('Dubina stabla')
plt.ylabel('MSE vrijednost')
plt.title('Krosvalidacija')
plt.legend()
plt.grid(True)
plt.show()

dt_regressor = DecisionTreeRegressor(max_depth=5, random_state=42)  
dt_regressor.fit(X_train, y_train)
y_pred = dt_regressor.predict(X_test)

print('Stablo odlucivanja')
#Mean Squared Error/Srednja kvadratna pogreška
mse = mean_squared_error(y_test, y_pred)
print(f'Srednja kvadratna pogreska (MSE): {mse:.4f}')

#Mean Absolute Error/Srednja apsolutna vrijednost 
mae = mean_absolute_error(y_test, y_pred)
print(f'Srednja apsolutna pogreska (MAE): {mae:.4f}')

