"""Demonstration GUI for the decision-quality pipeline.

A **view** over the research code, never a second copy of it. Nothing in this
package fits a model, builds a dataset, or computes a metric: it reads the
artefacts the pipeline already wrote and presents them.

CONTEXT.md §12 originally recorded "no backend/frontend — complexity without
academic justification". That decision was reversed on 24 December 2026 with a
justification it had not considered: the project is assessed partly by
demonstration, and a demonstration interface is not a product backend. The
reversal is recorded in CONTEXT.md §25, and the constraint that survives it is
this package's boundary — the pipeline must stay fully runnable, and fully
correct, with the GUI uninstalled.
"""
