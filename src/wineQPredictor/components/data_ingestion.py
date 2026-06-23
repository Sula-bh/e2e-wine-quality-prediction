import urllib.request as request

from wineQPredictor import logger
from wineQPredictor.entity.config_entity import DataIngestionConfig
from wineQPredictor.utils.common import get_size


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self) -> None:
        if not self.config.local_data_file.exists():
            logger.info(
                f"Downloading dataset from: {self.config.source_URL}"
            )

            filename, headers = request.urlretrieve(
                url=self.config.source_URL,
                filename=self.config.local_data_file,
            )

            logger.info(
                f"{filename} downloaded successfully!\nHeaders:\n{headers}"
            )

        else:
            logger.info(
                f"File already exists with size: {get_size(self.config.local_data_file)}"
            )