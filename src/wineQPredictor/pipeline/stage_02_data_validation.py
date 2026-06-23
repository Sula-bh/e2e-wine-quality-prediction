from wineQPredictor.components.data_validation import DataValidation
from wineQPredictor.config.configuration import ConfigurationManager


class DataValidationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()

        data_validation_config = config.get_data_validation_config()

        data_validation = DataValidation(
            config=data_validation_config
        )

        validation_status = (
            data_validation.validate_all_columns()
        )

        if not validation_status:
            raise ValueError("Data validation failed")

        return validation_status