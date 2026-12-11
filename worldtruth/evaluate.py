"""Command-line entry point for WorldTruth evaluation."""

from .evaluation.cli import main
from .evaluation.scoring import evaluate_pair as evaluate_pair


if __name__ == "__main__":
    main()
