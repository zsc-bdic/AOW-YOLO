# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from .predict import DetectionPredictor
from .train import DetectionTrainer
from .val import DetectionValidator
from .oawiou_loss_v11 import OAWv11Loss, OAWCfg


__all__ = "DetectionPredictor", "DetectionTrainer", "DetectionValidator","OAWv11Loss", "OAWCfg"


