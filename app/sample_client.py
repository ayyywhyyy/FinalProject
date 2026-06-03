import requests


API_URL = "http://127.0.0.1:5001/prediction/predict"

sample_orders = [
    {
        "Order_Date": "2024-12-31",
        "Product_Name": "Printer",
        "Category": "Office",
        "Region": "North",
        "Quantity": 4,
        "Sales": 3640
    },
    {
        "Order_Date": "2022-05-11",
        "Product_Name": "Tablet",
        "Category": "Electronics",
        "Region": "South",
        "Quantity": 5,
        "Sales": 5865
    },
    {
        "Order_Date": "2023-12-11",
        "Product_Name": "Laptop",
        "Category": "Electronics",
        "Region": "West",
        "Quantity": 9,
        "Sales": 6138
    }
]


for index, order in enumerate(sample_orders, start=1):
    response = requests.post(API_URL, json=order)

    print(f"\nSample Order {index}")
    print("Input:", order)
    print("Response:", response.json())

