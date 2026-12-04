"""Direct clients for open scholarly APIs, each implementing `litsynth.sources.Source`."""

from litsynth.sources.clients.crossref import CrossrefSource
from litsynth.sources.clients.openalex import OpenAlexSource

__all__ = ["CrossrefSource", "OpenAlexSource"]
