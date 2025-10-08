# oddball-code-challenge-repo-1759942247405-bergman-ai-ml

# Coding Challenge

## Problem Description
Josh, for the AI ML position you are applying for, we have prepared a coding challenge that assesses your ability to work with machine learning algorithms and data processing. This challenge is designed to test your skills at a senior level.

## Requirements
1. Implement a machine learning model to predict housing prices based on provided datasets.
2. Clean and preprocess the data, handling missing values and categorical variables.
3. Evaluate the model performance using appropriate metrics and report the results.
4. Document your code with comments explaining your approach and reasoning.

## Technical Specifications  
- Language: Python 3.x
- Libraries: Pandas, NumPy, Scikit-learn, Matplotlib
- Time Limit: 90 minutes
- Input: CSV files provided in the starter files
- Output: A trained model saved to a file and a report of the evaluation metrics

## Starter Files

### File 1: housing_data.csv
```csv
id,area,beds,bathrooms,price
1,1500,3,2,300000
2,2000,4,3,400000
3,850,2,1,150000
4,1200,3,2,250000
5,1800,4,2,350000
6,1600,3,2,330000
7,1100,2,1,200000
8,900,2,1,175000
9,1300,3,2,270000
10,1400,3,2,290000
```

### File 2: housing_model.py  
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib

# Load the dataset
data = pd.read_csv('housing_data.csv')

# Preprocess the data
data.dropna(inplace=True)
X = data[['area', 'beds', 'bathrooms']]
y = data['price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, predictions)
print(f'Mean Squared Error: {mse}')

# Save the model
joblib.dump(model, 'housing_model.pkl')
```

### File 3: requirements.txt  
```plaintext
pandas==1.3.3
numpy==1.21.2
scikit-learn==0.24.2
matplotlib==3.4.3
joblib==1.0.1
```

## Sample Data (if applicable)
The sample data is provided in the `housing_data.csv` file as shown above.

## Evaluation Criteria
- Correctness of model implementation and predictions
- Data preprocessing and handling of missing values
- Clarity and quality of documentation in the code
- Performance metrics reported accurately

## Submission Instructions
Please submit your completed files in a zip format. Include the following:
- The modified `housing_model.py` file
- The saved model file `housing_model.pkl`
- Any additional files you created during the challenge

Ensure all files are named correctly and maintain the same structure as provided.