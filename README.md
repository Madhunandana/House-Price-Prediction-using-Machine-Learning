# House Price Prediction

A machine learning project to predict house prices using the California Housing dataset. This project demonstrates data loading, exploration, preprocessing, model training, and evaluation using Python.

## Project Overview

This project builds two regression models to predict median house values in California districts:
1.  **Linear Regression**: A baseline model.
2.  **Random Forest Regressor**: A more advanced ensemble model for better accuracy.

The script evaluates both models using RMSE (Root Mean Squared Error) and R² Score.

## Dataset

The project uses a **synthetic dataset** generated within the script for demonstration purposes.
- **Samples**: 1,000
- **Features**: 8 (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude) - mimics California Housing structure.
- **Target**: MedHouseVal (Median House Value)

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the main script to train the models and see the results:

```bash
python hpp.py
```

## Output

The script will output:
- Dataset shape and basic statistics.
- Training progress.
- Evaluation metrics (RMSE and R²) for both models.
- A scatter plot comparing Actual vs. Predicted values for the Random Forest model.

## Dependencies

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
