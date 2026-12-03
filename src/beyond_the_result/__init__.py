"""Beyond the Result — decision-quality evaluation for football on-ball actions.

Package layout
--------------
``config``      Paths and environment-driven settings (import paths from here).
``data``        Ingestion and loading: StatsBomb, DFL, Wyscout, Impect; SPADL conversion.
``features``    Feasible-action-set construction and feature extraction.
``models``      xT surface, xG, and the selection / success / value models.
``evaluation``  Component metrics, Franks meta-metrics, and validation protocols.
``viz``         Pitch and result visualisation.

No modelling code exists yet — see PROGRESS.md for the current phase.
"""

__version__ = "0.1.0"

from beyond_the_result.config import paths, settings

__all__ = ["__version__", "paths", "settings"]
