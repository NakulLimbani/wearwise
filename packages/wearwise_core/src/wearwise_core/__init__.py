"""WearWise shared contracts. This package must never import heavy ML libraries."""

from wearwise_core.common import SCHEMA_VERSION

__version__ = "0.1.0"
__all__ = ["SCHEMA_VERSION", "__version__"]