import yaml
from pathlib import Path

def load_yaml(p: str):
    return yaml.safe_load(Path(p).read_text(encoding='utf-8'))
