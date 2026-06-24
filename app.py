import os

import pandas as pd
from flask import Flask, render_template, request

from wineQPredictor import logger
from wineQPredictor.config.configuration import ConfigurationManager
from wineQPredictor.pipeline.prediction import PredictionPipeline

config_manager = ConfigurationManager()

prediction_config = config_manager.get_prediction_config()

predictor = PredictionPipeline(prediction_config.model_path)

app = Flask(__name__)


@app.route("/", methods=["GET"])
def homePage():
    return render_template("index.html")


@app.route("/train", methods=["GET"])
def training():
    os.system("python main.py")
    return "Training Successful!"


@app.route("/predict", methods=["POST", "GET"])
def index():
    if request.method == "POST":
        try:
            fixed_acidity = float(request.form["fixed_acidity"])
            volatile_acidity = float(request.form["volatile_acidity"])
            citric_acid = float(request.form["citric_acid"])
            residual_sugar = float(request.form["residual_sugar"])
            chlorides = float(request.form["chlorides"])
            free_sulfur_dioxide = float(request.form["free_sulfur_dioxide"])
            total_sulfur_dioxide = float(request.form["total_sulfur_dioxide"])
            density = float(request.form["density"])
            pH = float(request.form["pH"])
            sulphates = float(request.form["sulphates"])
            alcohol = float(request.form["alcohol"])

            data = pd.DataFrame(
                [
                    [
                        fixed_acidity,
                        volatile_acidity,
                        citric_acid,
                        residual_sugar,
                        chlorides,
                        free_sulfur_dioxide,
                        total_sulfur_dioxide,
                        density,
                        pH,
                        sulphates,
                        alcohol,
                    ]
                ],
                columns=[
                    "fixed acidity",
                    "volatile acidity",
                    "citric acid",
                    "residual sugar",
                    "chlorides",
                    "free sulfur dioxide",
                    "total sulfur dioxide",
                    "density",
                    "pH",
                    "sulphates",
                    "alcohol",
                ],
            )

            prediction = predictor.predict(data)

            return render_template("results.html", prediction=round(float(prediction[0]), 2))

        except Exception as e:
            logger.exception(e)

            return render_template(
                "results.html",
                prediction="Prediction Failed"
            )

    else:
        return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
