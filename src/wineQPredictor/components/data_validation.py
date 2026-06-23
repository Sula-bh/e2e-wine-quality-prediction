import pandas as pd

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import DataValidationConfig


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_columns(self) -> bool:
        try:
            logger.info(
                f"Reading dataset from: {self.config.input_data_file}"
            )

            data = pd.read_csv(self.config.input_data_file)

            validation_status = True

            for col, expected_dtype in self.config.all_schema.items():

                if col not in data.columns:
                    logger.warning(
                        f"Missing column in dataset: {col}"
                    )
                    validation_status = False
                    break

                actual_dtype = str(data[col].dtype)

                if actual_dtype != expected_dtype:
                    logger.warning(
                        f"Column '{col}' has dtype "
                        f"'{actual_dtype}' but expected "
                        f"'{expected_dtype}'"
                    )
                    validation_status = False
                    break

            schema_columns = set(self.config.all_schema.keys())
            dataset_columns = set(data.columns)

            extra_columns = dataset_columns - schema_columns

            if extra_columns:
                logger.warning(
                    f"Unexpected columns found: {list(extra_columns)}"
                )
                validation_status = False

            with open(self.config.status_file, "w") as f:
                f.write(
                    f"Validation status: {validation_status}"
                )

            if validation_status:
                logger.info(
                    "Data validation completed successfully."
                )
            else:
                logger.warning(
                    "Data validation failed."
                )

            return validation_status

        except Exception as _:
            logger.exception(
                "Error occurred during data validation"
            )
            raise