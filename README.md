# Customer Churn Prediction — Neural Network Assignment

## Overview
This project builds a feed-forward neural network using TensorFlow/Keras to predict customer churn from telecom subscriber data.

## Dataset
- **File:** `customer_churn_nn.csv`
- **Rows:** 2000 customers | **Columns:** 17 features
- **Target:** `churn` (1 = Churned, 0 = Retained)
- **Class distribution:** ~1.5% churn (imbalanced)

## Repository Structure

```
├── customer_churn_nn.ipynb     # Main Colab notebook (submission file)
├── customer_churn_nn.csv       # Dataset
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── outputs/                    # Generated during notebook execution
    ├── churn_distribution.png
    ├── baseline_training.png
    ├── confusion_matrix_baseline.png
    ├── experiment_comparison.png
    ├── hyperparameter_bar_comparison.png
    └── hyperparameter_comparison.csv
```

## How to Run

### Google Colab (Recommended)
1. Upload `customer_churn_nn.csv` to your Colab session files
2. Open `customer_churn_nn.ipynb` in Google Colab
3. Run all cells (Runtime → Run all)

### Local
```bash
pip install -r requirements.txt
jupyter notebook customer_churn_nn.ipynb
```

## Assignment Tasks Covered
- **Task 1:** Dataset understanding — shape, dtypes, missing values, class distribution
- **Task 2:** Preprocessing — encoding, scaling, train/test split, pipeline
- **Task 3:** Neural network architecture — feed-forward with ReLU/Sigmoid
- **Task 4:** Training, evaluation, confusion matrix, classification report
- **Task 5:** 5 hyperparameter experiments with comparison table and plots
- **Task 6:** Written reflection on weights/biases, activation functions, learning rate, overfitting

## Key Libraries
- TensorFlow / Keras — neural network
- scikit-learn — preprocessing and evaluation metrics
- pandas / numpy — data manipulation
- matplotlib / seaborn — visualisation
