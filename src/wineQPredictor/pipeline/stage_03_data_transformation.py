from wineQPredictor.components.data_transformation import DataTransformation
from wineQPredictor.config.configuration import ConfigurationManager


class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()
        data_validation_config = config.get_data_validation_config()
        
        with open(data_validation_config.status_file, "r") as f:
            status = f.read().split(":")[-1].strip()


        if status != "True":
            raise ValueError("Data schema validation failed")

        data_transformation_config = config.get_data_transformation_config()

        data_transformation = DataTransformation(config=data_transformation_config)

        train, test = data_transformation.train_test_split()

        train_log, test_log = data_transformation.log_transform(train, test)

        data_transformation.save_train_test(train_log, test_log)
        
