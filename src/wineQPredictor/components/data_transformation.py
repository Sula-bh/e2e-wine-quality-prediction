import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def train_test_split(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = pd.read_csv(self.config.data_path, sep=";")

        train, test = train_test_split(
            data,
            test_size=0.2,
            random_state=42
        )

        logger.info(
            "Split data into training and test sets"
        )
        logger.info(f"Train shape: {train.shape}")
        logger.info(f"Test shape: {test.shape}")

        return train, test

    def log_transform(self, train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        log_cols = self.config.log_transform_columns

        logger.info(
            f"Applying log transformation to columns: {log_cols}"
        )

        train_log = train.copy()
        test_log = test.copy()

        for col in log_cols:
            train_log[col] = np.log1p(train_log[col])
            test_log[col] = np.log1p(test_log[col])

        logger.info("Log transformation completed")

        return train_log, test_log

    def save_train_test(self, train: pd.DataFrame, test: pd.DataFrame) -> None:
        train.to_csv(
            self.config.train_data_path,
            index=False
        )

        test.to_csv(
            self.config.test_data_path,
            index=False
        )

        logger.info(
            f"Training data saved at: {self.config.train_data_path}"
        )

        logger.info(
            f"Test data saved at: {self.config.test_data_path}"
        )