import json
from pathlib import Path
from typing import Any

import joblib
import yaml

from wineQPredictor import logger


def read_yaml(path_to_yaml: Path) -> dict:
    """reads yaml file and returns

    Args:
        path_to_yaml (Path): path to yaml file

    Raises:
        ValueError: if yaml file is empty

    Returns:
        dict: yaml content
    """
    try:
        with open(path_to_yaml) as yaml_file:
            content = yaml.safe_load(yaml_file)

            if content is None:
                raise ValueError("yaml file is empty")

            logger.info(f"yaml file: {path_to_yaml} loaded successfully")
            return content

    except Exception as e:
        raise e


def create_directories(path_to_directories: list, verbose: bool = True):
    """create list of directories

    Args:
        path_to_directories (list): list of directory paths
        verbose (bool): whether to log directory creation
    """
    for path in path_to_directories:
        Path(path).mkdir(parents=True, exist_ok=True)

        if verbose:
            logger.info(f"created directory at: {path}")


def save_json(path: Path, data: dict):
    """save json data

    Args:
        path (Path): path to json file
        data (dict): data to be saved in json file
    """
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

    logger.info(f"json file saved at: {path}")


def load_json(path: Path) -> dict:
    """load json file data

    Args:
        path (Path): path to json file

    Returns:
        dict: json content
    """
    with open(path) as f:
        content = json.load(f)

    logger.info(f"json file loaded successfully from: {path}")
    return content


def save_bin(data: Any, path: Path):
    """save binary file

    Args:
        data (Any): data to be saved as binary
        path (Path): path to binary file
    """
    joblib.dump(value=data, filename=path)
    logger.info(f"binary file saved at: {path}")


def load_bin(path: Path) -> Any:
    """load binary data

    Args:
        path (Path): path to binary file

    Returns:
        Any: object stored in the file
    """
    data = joblib.load(path)
    logger.info(f"binary file loaded from: {path}")
    return data


def get_size(path: Path) -> str:
    """get size in KB

    Args:
        path (Path): path of the file

    Returns:
        str: size in KB
    """
    size_in_kb = round(path.stat().st_size / 1024)
    return f"~ {size_in_kb} KB"