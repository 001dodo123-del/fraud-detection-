# Fraud Detection Model

A machine learning project for detecting fraudulent credit card transactions using Logistic Regression and scikit-learn pipelines.

## Project Overview

This project implements a fraud detection system that classifies credit card transactions as fraudulent or legitimate. It includes data preprocessing, model training, evaluation, and persistence for inference.

## Features

- **Data Loading & Exploration**: Load and analyze the credit card transaction dataset
- **Data Preprocessing**: Handle missing values and scale numeric features
- **Model Training**: Train a Logistic Regression classifier with pipelines
- **Model Evaluation**: Evaluate model performance using accuracy, confusion matrix, and classification reports
- **Model Persistence**: Save and load trained models using joblib and pickle
- **Inference**: Make predictions on new transactions

## Dataset

- **File**: `creditcard_2023.csv`
- **Content**: Credit card transaction data with features and fraud labels (Class)

## Project Structure

```
fraud detection/
├── fraud_detection.ipynb           # Main Jupyter notebook
├── creditcard_2023.csv             # Dataset
├── fraud_detection_model.joblib    # Trained model (joblib format)
├── fraud_model.pkl                 # Trained model (pickle format)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Installation

1. Clone or download this project
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Running the Notebook

1. Start Jupyter:
```bash
jupyter notebook
```

2. Open `fraud_detection.ipynb` and run the cells sequentially

### Workflow Overview

1. **Import Libraries**: Load required packages for data analysis and modeling
2. **Load Data**: Import the CSV dataset
3. **Explore Dataset**: Check shape, columns, missing values, and class distribution
4. **Preprocess Data**: Apply scaling and imputation using sklearn pipelines
5. **Train Model**: Train a Logistic Regression classifier
6. **Evaluate Model**: Calculate accuracy and classification metrics
7. **Save Model**: Persist the model for future use
8. **Make Predictions**: Use the trained model to classify new transactions

## Model Details

- **Algorithm**: Logistic Regression
- **Preprocessing**: 
  - Numeric features: Median imputation + Standard scaling
  - Categorical features: Most frequent imputation
- **Train/Test Split**: 80/20 ratio with stratified sampling
- **Hyperparameters**: max_iter=1000, random_state=42

## Model Performance

The model is evaluated using:
- **Accuracy Score**: Overall correctness of predictions
- **Confusion Matrix**: True positives, false positives, true negatives, false negatives
- **Classification Report**: Precision, recall, and F1-score per class

## Dependencies

See `requirements.txt` for the complete list of dependencies. Key packages:
- pandas: Data manipulation
- numpy: Numerical operations
- scikit-learn: Machine learning models and preprocessing
- matplotlib & seaborn: Data visualization
- joblib: Model persistence

## Files Generated

- `fraud_detection_model.joblib`: Trained model in joblib format
- `fraud_model.pkl`: Trained model in pickle format

## Loading and Using the Model

```python
import joblib

# Load the model
model = joblib.load('fraud_detection_model.joblib')

# Make predictions
predictions = model.predict(new_data)
```

## Author

Created for credit card fraud detection analysis

## License

Open for educational and research purposes
