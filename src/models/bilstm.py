from pathlib import Path 
import sys 
BASE_DIR = Path(__file__).parent.parent.parent.resolve()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from src.models.bilstm_sendataset import SentimentBiLSTMDataset
from features.load_data import load_data
from features.seed import set_seed
from features.Early_Stop import EarlyStopping
from features.get_class_weight import get_class_weights 
from features.trace_log import trace_log 
from checkpoints.save_checkpoint import save_checkpoint 
from src.evaluate import plot_line,plot_lr_vs_macro_f1

EPOCHS = 8 
DROP_OUT = 0.3
LEARNING_RATE = 1e-5
NUM_CLASSES  = 3
SEED = 42 

