"""Compatibility entry point for the shared, one-time model comparison.

All data filtering, label-time splitting, final Test predictions, and primary
logging now live in ``src.run_model_comparison``. Its log guard prevents an
accidental second evaluation of Test.
"""
from src.run_model_comparison import run_experiment


if __name__ == "__main__":
    run_experiment()
