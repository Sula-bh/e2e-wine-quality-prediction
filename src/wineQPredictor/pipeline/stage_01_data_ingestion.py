from wineQPredictor import logger
from wineQPredictor.components.data_ingestion import DataIngestion
from wineQPredictor.config.configuration import ConfigurationManager


class DataIngestionTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        logger.info(">>>>>> Data Ingestion Stage Started <<<<<<")

        config = ConfigurationManager()

        data_ingestion_config = config.get_data_ingestion_config()

        data_ingestion = DataIngestion(
            config=data_ingestion_config
        )

        data_ingestion.download_file()

        logger.info(">>>>>> Data Ingestion Stage Completed <<<<<<")