"""Which tests need Ray, the part of Flower that runs the simulation.

Ray has no build for Windows with Python 3.13, so those tests are skipped where it is missing.
``test_ray_is_missing_only_on_windows`` fails when that happens anywhere else.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

RAY_IS_MISSING = find_spec("ray") is None
WITHOUT_RAY = "Ray is not installed: it has no build for Windows with Python 3.13"

needs_ray = pytest.mark.skipif(RAY_IS_MISSING, reason=WITHOUT_RAY)
