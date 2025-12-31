import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_data():
    """
    Generates a synthetic House Price dataset for demonstration.
    """
    print("Generating synthetic dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    # Generate random features
    med_inc = np.random.normal(3.8, 1.9, n_samples)
    house_age = np.random.uniform(1, 52, n_samples)
    ave_rooms = np.random.normal(5.4, 2.5, n_samples)
    ave_bedrms = np.random.normal(1.1, 0.5, n_samples)
    population = np.random.uniform(200, 3000, n_samples)
    ave_occup = np.random.normal(3.0, 10.0, n_samples)
    latitude = np.random.uniform(32, 42, n_samples)
    longitude = np.random.uniform(-124, -114, n_samples)
    
    # Generate target (MedHouseVal) based on a linear combination + noise
    # Prices roughly in 100k range
    price = (0.5 * med_inc + 0.01 * house_age + 0.2 * ave_rooms + 
             -0.1 * ave_bedrms + 0.0001 * population - 0.002 * ave_occup + 
             -0.1 * latitude - 0.1 * longitude + np.random.normal(0, 0.5, n_samples))
    
    # Ensure no negative prices
    price = np.abs(price)

    data = {
        'MedInc': med_inc,
        'HouseAge': house_age,
        'AveRooms': ave_rooms,
        'AveBedrms': ave_bedrms,
        'Population': population,
        'AveOccup': ave_occup,
        'Latitude': latitude,
        'Longitude': longitude,
        'MedHouseVal': price
    }
    
    df = pd.DataFrame(data)
    
    print("Synthetic Dataset Generated Successfully!")
    print(f"Shape: {df.shape}")
    return df

def explore_data(df):
    """
    Prints basic info and description of the dataset.
    """
    print("\n--- Data Info ---")
    print(df.info())
    print("\n--- Data Description ---")
    print(df.describe())
    
    # Check for missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

def preprocess_data(df):
    """
    Helper to preprocess data if needed. 
    Here we just separate features and target.
    """
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
    return X, y

def train_models(X_train, y_train):
    """
    Trains Linear Regression and Random Forest models.
    """
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    return lr, rf

def evaluate_model(model, X_test, y_test, name="Model"):
    """
    Evaluates the model and prints metrics.
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n--- {name} Performance ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    return y_pred

def plot_results(y_test, y_pred, title):
    """
    Plots Actual vs Predicted values.
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.show()

def main():
    # 1. Load Data
    df = load_data()
    
    # 2. Explore Data
    explore_data(df)
    
    # 3. Preprocess
    X, y = preprocess_data(df)
    
    # 4. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Train Models
    print("\nTraining models...")
    lr_model, rf_model = train_models(X_train, y_train)
    
    # 6. Evaluate Linear Regression
    lr_pred = evaluate_model(lr_model, X_test, y_test, name="Linear Regression")
    
    # 7. Evaluate Random Forest
    rf_pred = evaluate_model(rf_model, X_test, y_test, name="Random Forest")
    
    # 8. Plot Results (Optional: Plotting Random Forest results)
    print("\nPlotting Random Forest Results...")
    plot_results(y_test, rf_pred, "Random Forest: Actual vs Predicted")

if __name__ == "__main__":
    main()
