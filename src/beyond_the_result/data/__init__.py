"""Dataset ingestion, loading, profiling and validation.

The data layer answers three questions, each in its own module:

``registry``     What datasets exist, where they live, and whether they reveal
                 player positions (the project's binding requirement).
``statsbomb``    How to read the primary corpus - streaming, read-only, with
                 known upstream defects handled rather than repaired.
``acquisition``  How to (re)download the primary corpus, idempotently.
``profiling``    What is actually in the corpus, measured from disk.

Loaders for the external datasets (DFL, Wyscout, Impect) are added here as they
are needed; `kloppy` already reads the DFL and SkillCorner formats.
"""

from beyond_the_result.data import acquisition, profiling, registry, statsbomb

__all__ = ["acquisition", "profiling", "registry", "statsbomb"]
