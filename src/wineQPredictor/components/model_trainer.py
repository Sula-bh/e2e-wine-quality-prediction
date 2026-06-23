import pandas as pd
from xgboost import XGBRegressor

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import ModelTrainerConfig
from wineQPredictor.utils.common import save_bin


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        logger.info(f"Loading training data from: {self.config.train_data_path}")

        train_data = pd.read_csv(self.config.train_data_path)

        logger.info(f"Training data shape: {train_data.shape}")

        train_x = train_data.drop(columns=[self.config.target_column])

        train_y = train_data[self.config.target_column]

        logger.info("Data loaded successfully")

        return train_x, train_y

    def train_model(self, train_x:pd.DataFrame, train_y: pd.Series):
        logger.info(f"Initializing XGBRegressor with parameters: {self.config.params}")

        model = XGBRegressor(
            random_state=42,
            **self.config.params
        )

        logger.info("Training model")

        model.fit(train_x, train_y)

        logger.info("Model training completed")

        return model

        
    def save_model(self, model):
        logger.info(f"Saving model to: {self.config.model_path}")

        save_bin(model, self.config.model_path)

        logger.info("Model saved successfully")