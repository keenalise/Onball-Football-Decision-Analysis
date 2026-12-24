"""Interactive 3D match viewer.

Three layers, deliberately separate:

``payload``
    On-disk tracking -> a JSON-serialisable segment. Pure Python, no Streamlit.
``component``
    A ``declare_component`` wrapper and argument assembly.
``frontend/``
    Static HTML/JS/CSS served to the browser, with Three.js vendored.

Nothing here imports the modelling code, and the modelling code does not import
this package. The viewer reads what the pipeline wrote; it never computes a
prediction of its own.
"""

from .payload import Segment, read_segment

__all__ = ["Segment", "read_segment"]
