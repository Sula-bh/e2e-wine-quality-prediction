import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import ModelTrainerConfig
from wineQPredictor.utils.common import load_bin, save_bin


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def load_preprocessor(self):
        logger.info(f"Loading preprocessor from: {self.config.preprocessor_path}")

        preprocessor = load_bin(self.config.preprocessor_path)

        logger.info("Preprocessor loaded successfully")

        return preprocessor

    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        logger.info(f"Loading training data from: {self.config.train_data_path}")

        train_data = pd.read_csv(self.config.train_data_path)

        logger.info(f"Training data shape: {train_data.shape}")

        train_x = train_data.drop(columns=[self.config.target_column])

        train_y = train_data[self.config.target_column]

        logger.info("Data loaded successfully")

        return train_x, train_y

    def train_model(self, train_x: pd.DataFrame, train_y: pd.Series):
        logger.info(f"Initializing XGBRegressor with parameters: {self.config.params}")

        model = XGBRegressor(random_state=42, **self.config.params)

        logger.info("Training model")

        model.fit(train_x, train_y)

        logger.info("Model training completed")

        return model

    def create_pipeline(self, preprocessor, model):
        logger.info("Creating inference pipeline")

        final_pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        return final_pipeline

    def save_model(self, pipeline: Pipeline):
        logger.info(f"Saving pipeline to: {self.config.model_path}")

        save_bin(pipeline, self.config.model_path)

        logger.info("Pipeline saved successfully")
