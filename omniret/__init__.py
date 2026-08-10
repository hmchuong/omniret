"""Clean OmniRet implementation."""

from .config import OmniRetDataConfig
from .config import OmniRetModelConfig
from .config import OmniRetTrainConfig
from .config import stage_config
from .embedding import OmniRetEmbedder

__all__ = ["OmniRetDataConfig", "OmniRetEmbedder", "OmniRetModelConfig", "OmniRetTrainConfig", "stage_config"]
