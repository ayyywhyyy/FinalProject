import os
import joblib
import pandas as pd

from flask import Flask, request
from flask_restx import Api, Resource, fields


MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "profit_model.pkl")

app = Flask(__name__)

api = Api(
    app,
    version="1.0",
    title="E-Commerce Profit Prediction API",
    description="A REST API that predicts profit for e-commerce orders.",
    doc="/swagger"
)

ns = api.namespace("prediction", description="Profit prediction operations")

prediction_input = api.model(
    "PredictionInput",
    {
        "Order_Date": fields.String(
            required=True,
            description="Order date in YYYY-MM-DD format",
            example="2024-12-31"
        ),
        "Product_Name": fields.String(
            required=True,
            description="Name of the product",
            example="Printer"
        ),
        "Category": fields.String(
            required=True,
            description="Product category",
            example="Office"
        ),
        "Region": fields.String(
            required=True,
            description="Sales region",
            example="North"
        ),
        "Quantity": fields.Integer(
            required=True,
            description="Quantity ordered",
            example=4
        ),
        "Sales": fields.Float(
            required=True,
            description="Total sales amount",
            example=3640
        )
    }
)


def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


@app.route("/")
def home():
    return {
        "message": "E-Commerce Profit Prediction API is running",
        "swagger": "/swagger",
        "predict_endpoint": "/prediction/predict"
    }


def prepare_input(data):
    df = pd.DataFrame([data])

    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df["Order_Year"] = df["Order_Date"].dt.year
    df["Order_Month"] = df["Order_Date"].dt.month
    df["Order_Day"] = df["Order_Date"].dt.day

    df = df.drop(columns=["Order_Date"])

    return df


@ns.route("/predict")
class PredictProfit(Resource):

    @api.expect(prediction_input)
    def post(self):
        try:
            data = request.get_json()

            required_fields = [
                "Order_Date",
                "Product_Name",
                "Category",
                "Region",
                "Quantity",
                "Sales"
            ]

            for field in required_fields:
                if field not in data:
                    return {"error": f"Missing required field: {field}"}, 400

            input_df = prepare_input(data)
            prediction = model.predict(input_df)[0]

            return {
                "input": data,
                "predicted_profit": round(float(prediction), 2)
            }

        except Exception as e:
            return {"error": str(e)}, 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=True)

