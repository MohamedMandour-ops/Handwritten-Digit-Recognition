"""Shared settings used by every module."""
RANDOM_STATE = 42
DATA_PATH = "train.csv"
MODEL_DIR = "models"
RESULTS_DIR = "results"
SAMPLE_SIZE = 7453
HOG_PARAMS = {"orientations": 9, "pixels_per_cell": (4, 4),
              "cells_per_block": (2, 2), "block_norm": "L2-Hys"}
