"""
predict_ui.py – Simple CLI tool to predict house prices using the saved model.
Usage: python predict_ui.py
"""

import pickle
import numpy as np

def load_model(path='model.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)

def get_float(prompt, low, high):
    while True:
        try:
            val = float(input(prompt))
            if low <= val <= high:
                return val
            print(f"  ⚠  Please enter a value between {low} and {high}.")
        except ValueError:
            print("  ⚠  Please enter a valid number.")

def main():
    print("\n" + "="*55)
    print("  🏠  California House Price Predictor")
    print("      Linear Regression Model – Task 1")
    print("="*55)

    try:
        model = load_model()
    except FileNotFoundError:
        print("\n❌ model.pkl not found. Run the notebook first to save the model.")
        return

    print("\nEnter the house block details:\n")

    MedInc     = get_float("  Median Income (e.g. 3.5 = $35,000)      [0.5 – 15]: ", 0.5, 15)
    HouseAge   = get_float("  Median House Age in years                [1 – 52]: ", 1, 52)
    AveRooms   = get_float("  Average Rooms per household              [1 – 20]: ", 1, 20)
    AveBedrms  = get_float("  Average Bedrooms per household           [0.5 – 6]: ", 0.5, 6)
    Population = get_float("  Block Population                         [10 – 35000]: ", 10, 35000)
    AveOccup   = get_float("  Average Occupants per household          [1 – 10]: ", 1, 10)
    Latitude   = get_float("  Latitude (California: 32.5 – 42.0)      [32.5 – 42]: ", 32.5, 42)
    Longitude  = get_float("  Longitude (California: -124.5 – -114.0) [-124.5 – -114]: ", -124.5, -114)

    features = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                          Population, AveOccup, Latitude, Longitude]])
    prediction = model.predict(features)[0]

    print("\n" + "-"*55)
    print(f"  📊  Predicted Median House Value:")
    print(f"      ${prediction * 100_000:,.0f}  (${prediction:.4f} × $100,000)")
    print("-"*55)

    print("\n  Model info:")
    print(f"  • Type       : Linear Regression (sklearn)")
    print(f"  • Intercept  : {model.intercept_:.4f}")
    print(f"  • Features   : 8")
    print("\n  Note: This is a baseline model. Accuracy improves with")
    print("  feature scaling and non-linear models (R² ≈ 0.42 baseline).")
    print()

if __name__ == '__main__':
    main()
