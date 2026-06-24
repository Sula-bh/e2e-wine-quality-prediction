import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import ModelEvaluationConfig
from wineQPredictor.utils.common import load_bin, save_json


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    
    def model_predict(self) -> tuple[pd.Series, np.ndarray]:
        logger.info(f"Loading test data from: {self.config.test_data_path}")

        test_data = pd.read_csv(self.config.test_data_path)

        logger.info(f"Test data shape: {test_data.shape}")

        logger.info(f"Loading pipeline from: {self.config.model_path}")

        pipeline = load_bin(self.config.model_path)

        X_test = test_data.drop(columns=[self.config.target_column])
        y_test = test_data[self.config.target_column]

        logger.info("Generating predictions")
        
        y_pred = pipeline.predict(X_test)

        logger.info("Predictions generated successfully")

        return y_test, y_pred

    def evaluate_model(self, true: pd.Series, predicted: np.ndarray):
        mae = mean_absolute_error(true, predicted)
        mse = mean_squared_error(true, predicted)
        rmse = np.sqrt(mse)
        r2_square = r2_score(true, predicted)
        return mae, rmse, r2_square
    

    def save_results(self, y_test: pd.Series, y_pred: np.ndarray):
        logger.info("Calculating evaluation metrics")

        mae, rmse, r2_square = self.evaluate_model(y_test, y_pred)
        
        scores = {
            "rmse": float(rmse),
            "mae": float(mae),
            "r2": float(r2_square),
        }

        logger.info(f"RMSE: {rmse:.4f}")
        logger.info(f"MAE: {mae:.4f}")
        logger.info(f"R2 Score: {r2_square:.4f}")

        logger.info(f"Saving metrics to: {self.config.metrics_file_path}")
        
        save_json(self.config.metrics_file_path, scores)

        logger.info("Metrics saved successfully")