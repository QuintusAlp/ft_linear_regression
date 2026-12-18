import json
import math
import sys
from pathlib import Path


def load_theta_parameters(file_path):
    """Load the trained theta parameters from theta.json"""
    
    try:
        file = Path(file_path)
        if not file.exists() or not file.is_file():
            raise FileNotFoundError
        with open(file_path, 'r') as f:
            params = json.load(f)
            theta0, theta1 = float(params["theta0"]), float(params["theta1"])
            print("Model loaded successfully!")
            return theta0, theta1
    except FileNotFoundError:
        print("Error: theta.json not found. Please run the training program first.")
        return 0, 0
    except (KeyError, TypeError, ValueError):
        print("Error: Invalid theta.json file format.")
        return 0, 0

def predict_price(mileage, theta0, theta1):
    """Predict car price based on mileage using linear regression"""
    return theta0 + theta1 * mileage

def get_mileage_input():
    """Get mileage input from user with validation"""
    while True:
        try:
            mileage = float(input("Enter the mileage: "))
            if not math.isfinite(mileage):
                print("Invalid input. Please enter a finite number.")
                continue
            if mileage < 0:
                print("Mileage cannot be negative. Please enter a positive value.")
                continue
            return mileage
        except ValueError:
            print("Invalid input. Please enter a valid number.")
        except (EOFError, KeyboardInterrupt):
            print("\nNo mileage given. Exiting.")
            sys.exit(1)

def main():
    print("=== Car Price Prediction ===\n")
    
    # Load trained model parameters
    theta0, theta1 = load_theta_parameters('theta.json')
    
    print(f"Linear regression equation: price = {theta0:.2f} + {theta1:.6f} * mileage\n")
    
    # Get mileage input and predict price
    mileage = get_mileage_input()
    predicted_price = predict_price(mileage, theta0, theta1)
    
    print(f"Predicted price for {mileage:,.0f} km: {predicted_price:,.2f}")

if __name__ == "__main__":
    main()
