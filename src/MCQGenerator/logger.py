import logging
import os

log_path = os.path.join(os.getcwd(), "logs")
os.makedirs(log_path, exist_ok=True)

LOG_FILE = os.path.join(log_path, "running_logs.log")

logging.basicConfig(
    filename=LOG_FILE,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger("MCQGenerator")