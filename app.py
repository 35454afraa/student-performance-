from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__)

# ==========================================
# 1. THE BRAIN (Machine Learning Model)
# ==========================================
# We define our data and train the model immediately when the server starts
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 3.5, 5.5, 7.5, 8.5],
    'Attendance_Percentage': [70, 75, 80, 85, 90, 95, 98, 90, 99, 65, 78, 88, 92, 96],
    'Sleep_Hours': [8, 7, 7, 6, 8, 7, 6, 8, 7, 5, 6, 7, 8, 7],
    'Marks': [50, 55, 65, 70, 75, 82, 88, 92, 98, 45, 60, 78, 85, 95]
}
df = pd.DataFrame(data)
X = df[['Study_Hours', 'Attendance_Percentage', 'Sleep_Hours']]
y = df['Marks']

# Initialize and train our model
model = LinearRegression()
model.fit(X, y)

# ==========================================
# 2. THE ROUTES (Handing User Requests)
# ==========================================

@app.route('/')
def home():
    # This sends the HTML page to the user's browser
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # This is the "Backend" API that takes data and returns a prediction
    try:
        # Get data from the webpage
        user_data = request.get_json()
        
        study = float(user_data['study_hours'])
        attendance = float(user_data['attendance'])
        sleep = float(user_data['sleep_hours'])

        # Create a small table for the model to read
        input_features = pd.DataFrame([[study, attendance, sleep]], 
                                     columns=['Study_Hours', 'Attendance_Percentage', 'Sleep_Hours'])
        
        # Make the prediction
        prediction = model.predict(input_features)[0]

        # Send the answer back to the UI
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("Backend is running at http://127.0.0.1:5000")
    app.run(debug=True)
