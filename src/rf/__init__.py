"""RF classification module (Layer 1).

Trained and evaluated on the public DroneRF dataset (Al-Sa'd et al., 2019,
doi:10.17632/f4c2b4n755.1) — real recorded RF, not simulation.

Public surface:
    RFDetector  -- raw receiver samples -> ModalityOutput
    RFSpectrogramCNN, build_model -- the classifier
    RFWindowDataset, discover_segments, split_segments -- data plumbing
"""

from src.rf.dataset import RFWindowDataset, discover_segments, split_segments
from src.rf.detector import RFDetector
from src.rf.labels import decode_bui, label_for_bui
from src.rf.model import RFSpectrogramCNN, build_model

__all__ = [
    "RFDetector",
    "RFSpectrogramCNN",
    "RFWindowDataset",
    "build_model",
    "decode_bui",
    "discover_segments",
    "label_for_bui",
    "split_segments",
]
