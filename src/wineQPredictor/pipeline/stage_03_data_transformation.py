from wineQPredictor.components.data_transformation import DataTransformation


class DataTransformationTrainingPipeline:
    def __init__(self, config_manager):
        self.config = config_manager

    def main(self):
        data_transformation_config = self.config.get_data_transformation_config()

        data_transformation = DataTransformation(config=data_transformation_config)

        train, test = data_transformation.split_data()

        preprocessor = data_transformation.create_preprocessor()

        data_transformation.fit_preprocessor(preprocessor, train)

        data_transformation.save_train_test(train, test)
        
