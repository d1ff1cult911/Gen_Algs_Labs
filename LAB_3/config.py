
from pathlib import Path

SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

NUM_SAMPLES = 240
TEST_SIZE = 0.2
X_MIN = -2.0
X_MAX = 2.0
NOISE_STD = 0.25

TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
