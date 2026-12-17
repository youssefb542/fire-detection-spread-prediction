"""firewatch: fire/smoke detection coupled with short-term fire spread estimation.

Model 1 (``firewatch.detection``) detects visible flames and smoke in images.
Model 2 (``firewatch.spread``) estimates which grid cells may be affected in the
next 1, 3 or 6 hours. ``firewatch.coupling`` connects the two while keeping
observations and model outputs separate.
"""

__version__ = "0.1.0"
