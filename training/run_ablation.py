"""Repeat the matched LSTM runs with decay removed or positive weighting disabled."""

from training.settings import ABLATIONS
from training.train_lstm import arguments, run_experiments


if __name__ == "__main__":
    run_experiments(ABLATIONS, arguments(__doc__))
