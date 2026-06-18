import logging
import sys
from pathlib import Path

logging_str = "[%(asctime)s: %(levelname)s: %(module)s: %(name)s: %(message)s]"

log_dir = Path("logs")
log_filepath = log_dir / "running_logs.log"

log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format=logging_str,
    handlers=[
        logging.FileHandler(log_filepath), 
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("wineQLogger")
