from pathlib import Path

from wineQPredictor.constants import (
    CONFIG_FILE_PATH,
    PARAMS_FILE_PATH,
    SCHEMA_FILE_PATH,
)
from wineQPredictor.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
    PredictionConfig,
)
from wineQPredictor.utils.common import create_directories, read_yaml


class ConfigurationManager:
    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH,
        schema_filepath=SCHEMA_FILE_PATH,
    ):

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        self.schema = read_yaml(schema_filepath)

        create_directories([self.config["artifacts_root"]])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config["data_ingestion"]

        create_directories([config["root_dir"]])

        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config["root_dir"]),
            source_URL=config["source_URL"],
            local_data_file=Path(config["local_data_file"]),
        )

        return data_ingestion_config

    def get_data_validation_config(self) -> DataValidationConfig:
        config = self.config["data_validation"]
        schema = self.schema["COLUMNS"]

        create_directories([config["root_dir"]])

        data_validation_config = DataValidationConfig(
            root_dir=Path(config["root_dir"]),
            input_data_file=Path(config["input_data_file"]),
            status_file=Path(config["status_file"]),
            all_schema=schema,
        )

        return data_validation_config

    def get_data_transformation_config(self) -> DataTransformationConfig:
        config = self.config["data_transformation"]

        create_directories([config["root_dir"]])

        data_transformation_config = DataTransformationConfig(
            root_dir=Path(config["root_dir"]),
            data_path=Path(config["data_path"]),
            train_data_path=Path(config["train_data_path"]),
            test_data_path=Path(config["test_data_path"]),
            preprocessor_path=Path(config["preprocessor_path"]),
            target_column=self.schema["TARGET_COLUMN"]["name"],
            log_transform_columns=config["log_transform_columns"],
        )

        return data_transformation_config

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        config = self.config["model_trainer"]

        create_directories([config["root_dir"]])

        model_trainer_config = ModelTrainerConfig(
            root_dir=Path(config["root_dir"]),
            train_data_path=Path(config["train_data_path"]),
            preprocessor_path=Path(
                self.config["data_transformation"]["preprocessor_path"]
            ),
            model_path=Path(config["model_path"]),
            model_type=config["model_type"],
            params=self.params[config["model_type"]],
            target_column=self.schema["TARGET_COLUMN"]["name"],
        )

        return model_trainer_config

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        config = self.config["model_evaluation"]

        create_directories([config["root_dir"]])

        model_evaluation_config = ModelEvaluationConfig(
            root_dir=Path(config["root_dir"]),
            test_data_path=Path(config["test_data_path"]),
            model_path=Path(config["model_path"]),
            metrics_file_path=Path(config["metrics_file_path"]),
            target_column=self.schema["TARGET_COLUMN"]["name"],
        )

        return model_evaluation_config
    
    def get_prediction_config(self) -> PredictionConfig:
        return PredictionConfig(
            model_path=Path(
                self.config["model_trainer"]["model_path"]
            )
        )