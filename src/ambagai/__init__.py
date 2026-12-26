"""AmbagAI: simulation of inclusion-aware client selection for federated surge-demand prediction.

Simulation logic (availability, timing, selection, metrics) is framework-free: it never
imports torch or Flower. Only the model, training and engine modules touch torch, and only
the package ``engine/flower/`` touches Flower.
"""

__version__ = "0.1.0"
