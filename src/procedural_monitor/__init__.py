"""No model downloading or inference occurs at import time."""
from .api import Monitor

def load_monitor(*,model_name='Qwen/Qwen2.5-0.5B-Instruct',checkpoint_path,config_path=None):
    """checkpoint_path is the directory holding genuine detector artifacts."""
    return Monitor(model_name,checkpoint_path,config_path)
