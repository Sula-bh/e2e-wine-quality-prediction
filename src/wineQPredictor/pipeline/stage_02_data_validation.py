from wineQPredictor.components.data_validation import DataValidation


class DataValidationTrainingPipeline:
    def __init__(self, config_manager):
        self.config_manager = config_manager

    def main(self):
        data_validation_config = self.config.get_data_validation_config()

        data_validation = DataValidation(
            config=data_validation_config
        )

        validation_status = (
            data_validation.validate_all_columns()
        )

        if not validation_status:
            raise ValueError("Data validation failed")

        return validation_status