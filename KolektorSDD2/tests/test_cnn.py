"""Synthetic contract checks for the compact CNN architecture."""

import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import pytest

from kolektorsdd2.cnn import build_model


@pytest.mark.parametrize("size", [(160, 448), (96, 256)])
def test_model_accepts_rgb_uint8_and_returns_finite_logit(size):
    width, height = size
    model = build_model(size)
    output = model(np.zeros((2, height, width, 3), dtype=np.uint8), training=False)
    assert tuple(output.shape) == (2, 1)
    assert np.isfinite(output.numpy()).all()
    assert isinstance(model, keras.Model)
