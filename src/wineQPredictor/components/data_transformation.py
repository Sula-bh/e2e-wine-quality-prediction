import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import DataTransformationConfig
from wineQPredictor.utils.common import save_bin


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def split_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = pd.read_csv(self.config.data_path, sep=";")

        train, test = train_test_split(
            data,
            test_size=0.2,
            random_state=42,
        )

        logger.info("Split data into training and test sets")
        logger.info(f"Train shape: {train.shape}")
        logger.info(f"Test shape: {test.shape}")

        return train, test

    def create_preprocessor(self) -> ColumnTransformer:
        logger.info("Creating preprocessing pipeline")

        log_transformer = FunctionTransformer(
            np.log1p,
            validate=False,
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "log_transform",
                    log_transformer,
                    self.config.log_transform_columns,
                )
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )

        preprocessor.set_output(transform="pandas")

        logger.info("Preprocessing pipeline created")

        return preprocessor

    def fit_preprocessor(
        self,
        preprocessor: ColumnTransformer,
        train: pd.DataFrame,
    ) -> ColumnTransformer:

        logger.info("Fitting preprocessor")

        train_x = train.drop(columns=[self.config.target_column])

        preprocessor.fit(train_x)

        save_bin(
            preprocessor,
            self.config.preprocessor_path,
        )

        logger.info(f"Preprocessor saved at: {self.config.preprocessor_path}")

        return preprocessor

    def transform_data(
        self,
        preprocessor: ColumnTransformer,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

        logger.info("Transforming training and test data")

        train_x = train.drop(columns=[self.config.target_column])

        train_y = train[self.config.target_column]

        test_x = test.drop(columns=[self.config.target_column])

        test_y = test[self.config.target_column]

        train_x_transformed = preprocessor.transform(train_x)

        test_x_transformed = preprocessor.transform(test_x)

        train_x_transformed[self.config.target_column] = train_y.values

        test_x_transformed[self.config.target_column] = test_y.values

        logger.info("Data transformation completed")

        return (
            train_x_transformed,
            test_x_transformed,
        )

    def save_train_test(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> None:

        train.to_csv(
            self.config.train_data_path,
            index=False,
        )

        test.to_csv(
            self.config.test_data_path,
            index=False,
        )

        logger.info(f"Training data saved at: {self.config.train_data_path}")

        logger.info(f"Test data saved at: {self.config.test_data_path}")
