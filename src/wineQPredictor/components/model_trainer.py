import joblib
import pandas as pd
from xgboost import XGBRegressor

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import ModelTrainerConfig


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def train_model(self):
        logger.info(f"Loading training data from: {self.config.train_data_path}")

        train_data = pd.read_csv(self.config.train_data_path)

        logger.info(f"Training data shape: {train_data.shape}")

        train_x = train_data.drop(columns=[self.config.target_column])

        train_y = train_data[self.config.target_column]

        logger.info(f"Initializing XGBRegressor with parameters: {self.config.params}")

        model = XGBRegressor(
            random_state=42,
            **self.config.params
        )

        logger.info("Training model")

        model.fit(train_x, train_y)

        logger.info(f"Saving model to: {self.config.model_path}")

        joblib.dump(model, self.config.model_path)

        logger.info("Model training completed successfully")