import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# ==========================================
# 1. DATA CREATION (Dataset)
# ==========================================
# We create a simple dataset using a Python dictionary
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 3.5, 5.5, 7.5, 8.5],
    'Attendance_Percentage': [70, 75, 80, 85, 90, 95, 98, 90, 99, 65, 78, 88, 92, 96],
    'Sleep_Hours': [8, 7, 7, 6, 8, 7, 6, 8, 7, 5, 6, 7, 8, 7],
    'Marks': [50, 55, 65, 70, 75, 82, 88, 92, 98, 45, 60, 78, 85, 95]
}

# Convert the dictionary into a Pandas DataFrame (a 2D table)
df = pd.DataFrame(data)

print("--- 1. Sample Dataset ---")
print(df.head(6))  # Show the first 6 rows
print("\n")

# ==========================================
# 2. VISUALIZATION
# ==========================================
# Create a scatter plot of Study Hours vs Marks
plt.figure(figsize=(8, 5))
plt.scatter(df['Study_Hours'], df['Marks'], color='purple', label='Student Data')
plt.title('Study Hours vs Marks')
plt.xlabel('Study Hours (per day)')
plt.ylabel('Marks (out of 100)')
plt.grid(True)
plt.savefig('study_vs_marks.png') # Save the graph as an image file
print("--- 2. Visualization ---")
print("Graph saved successfully as 'study_vs_marks.png'\n")

# ==========================================
# 3. DATA PREPARATION
# ==========================================
# X: Features (Factors we use to predict)
X = df[['Study_Hours', 'Attendance_Percentage', 'Sleep_Hours']]

# y: Target (What we want to predict)
y = df['Marks']

# Split data: 80% for training the model, 20% for testing the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 4. MODEL TRAINING
# ==========================================
# Initialize the Linear Regression model
model = LinearRegression()

# Train the model using the training data
model.fit(X_train, y_train)

# ==========================================
# 5. MODEL EVALUATION
# ==========================================
# Make predictions on the test data
y_pred = model.predict(X_test)

# Calculate accuracy score (R-squared)
accuracy = r2_score(y_test, y_pred)
print("--- 3. Model Accuracy ---")
print(f"Accuracy Score: {accuracy * 100:.2f}%")
print("(This means our model can explain most of the patterns in the data!)\n")

# ==========================================
# 6. USER INPUT PREDICTION
# ==========================================
print("--- 4. Predict Your Own Marks! ---")
try:
    # Take input from the user
    user_study = float(input("Enter your Study Hours (e.g., 5): "))
    user_attendance = float(input("Enter your Attendance Percentage (e.g., 85): "))
    user_sleep = float(input("Enter your Sleep Hours (e.g., 7): "))
    
    # Store user input in a new DataFrame
    user_data = pd.DataFrame({
        'Study_Hours': [user_study],
        'Attendance_Percentage': [user_attendance],
        'Sleep_Hours': [user_sleep]
    })
    
    # Predict marks for the user
    predicted_mark = model.predict(user_data)
    
    # Display the result
    print(f"\n=> Based on your inputs, your predicted Marks are: {predicted_mark[0]:.2f}/100")
    
except ValueError:
    print("Invalid input! Please run the script again and enter only numbers.")
