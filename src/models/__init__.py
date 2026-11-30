"""
src/models

Solvers used by the pipeline: Compressed VQA (quantum), genetic algorithm
and Gurobi (classical).

The Compressed VQA circuit implementation (``compressed_vqa.py`` and its base
class ``optimizationAlgorithm.py``) is NOT distributed with this repository.
It implements the qubit-efficient encoding of Tan et al., Quantum 5, 454 (2021),
and was provided by the research group the thesis was carried out with.

Place both files in ``src/models/`` to enable the CVQA arm. Without them,
every other part of the pipeline (SHAP, GA, Gurobi, the evaluators, the Walsh
analysis) still imports and runs; only constructing ``CompressedVQA`` fails.
"""

try:
    from src.models.compressed_vqa import CompressedVQA  # noqa: F401
    CVQA_AVAILABLE = True
except ImportError:
    CVQA_AVAILABLE = False

    class CompressedVQA:  # placeholder so imports and subclassing still work
        """Placeholder raised when the CVQA implementation is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "CompressedVQA is not included in this repository. Place "
                "compressed_vqa.py and optimizationAlgorithm.py in src/models/ "
                "to run the CVQA arm (see README, 'Compressed VQA solver')."
            )
