"""The control panel: see the project's state, run its steps, read its results.

A layer over the pipeline, never part of it. It starts the same scripts a
terminal would and reads the files they write; it fits nothing and changes no
number. Nothing under ``features/``, ``models/`` or ``evaluation/`` may import
it, and the pipeline must run without Streamlit installed.

- :mod:`steps`  -- what the pipeline's steps are, in plain language
- :mod:`jobs`   -- starting, watching and stopping one script at a time
- :mod:`runner` -- the small process that wraps a running script
- :mod:`charts` -- the pitch and the result charts
"""
