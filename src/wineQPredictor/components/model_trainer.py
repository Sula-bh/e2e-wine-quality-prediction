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

    def create_pipeline(self, preprocessor) -> Pipeline:
        logger.info("Creating inference pipeline")

        logger.info(f"Initializing XGBRegressor with parameters: {self.config.params}")

        model = XGBRegressor(random_state=42, **self.config.params)

        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        return pipeline

    def train_pipeline(
        self, pipeline: Pipeline, train_x: pd.DataFrame, train_y: pd.Series
    ) -> Pipeline:

        logger.info("Training pipeline")

        pipeline.fit(
            train_x,
            train_y,
        )

        logger.info("Pipeline training completed")

        return pipeline

    def save_pipeline(self, pipeline: Pipeline):
        logger.info(f"Saving pipeline to: {self.config.model_path}")

        save_bin(pipeline, self.config.model_path)

        logger.info("Pipeline saved successfully")
