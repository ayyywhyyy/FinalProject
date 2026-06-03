import json
from app.app import app


def test_swagger_endpoint():
    tester = app.test_client()
    response = tester.get("/swagger")

    assert response.status_code == 200


def test_prediction_endpoint():
    tester = app.test_client()

    sample_input = {
        "Order_Date": "2024-12-31",
        "Product_Name": "Printer",
        "Category": "Office",
        "Region": "North",
        "Quantity": 4,
        "Sales": 3640
    }

    response = tester.post(
        "/prediction/predict",
        data=json.dumps(sample_input),
        content_type="application/json"
    )

    assert response.status_code == 200
    data = json.loads(response.data)
    assert "predicted_profit" in data

