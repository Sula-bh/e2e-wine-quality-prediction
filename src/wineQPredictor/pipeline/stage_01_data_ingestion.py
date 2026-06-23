from wineQPredictor.components.data_ingestion import DataIngestion


class DataIngestionTrainingPipeline:
    def __init__(self, config_manager):
        self.config = config_manager

    def main(self):
        data_ingestion_config = self.config.get_data_ingestion_config()

        data_ingestion = DataIngestion(
            config=data_ingestion_config
        )

        data_ingestion.download_file()