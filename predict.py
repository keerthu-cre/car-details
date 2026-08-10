import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/car_price_model.pkl")

# Get car details
brand = input("Enter Brand: ")
year = int(input("Enter Year: "))
km_driven = int(input("Enter KM Driven: "))
fuel = input("Enter Fuel Type: ")
transmission = input("Enter Transmission: ")
owner = int(input("Enter Number of Owners: "))
mileage = float(input("Enter Mileage: "))
engine = float(input("Enter Engine Capacity: "))
power = float(input("Enter Horsepower: "))

# Calculate car age
car_age = 2026 - year

# Create input data
car = pd.DataFrame([{
    "Brand": brand,
    "Year": year,
    "KM_Driven": km_driven,
    "Fuel": fuel,
    "Transmission": transmission,
    "Owner": owner,
    "Mileage": mileage,
    "Engine": engine,
    "Power": power,
    "Car_Age": car_age
}])

# Predict price
prediction = model.predict(car)

print("\nPredicted Car Price: ₹", round(prediction[0]))