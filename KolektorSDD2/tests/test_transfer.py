"""Synthetic architecture checks for frozen MobileNet transfer learning."""

import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np

from kolektorsdd2.transfer import build_model


def test_frozen_mobilenet_accepts_rgb_uint8_without_network():
    model = build_model((160, 448), weights=None)
    output = model(np.zeros((1, 448, 160, 3), dtype=np.uint8), training=False)
    assert tuple(output.shape) == (1, 1)
    assert np.isfinite(output.numpy()).all()
    base = model.get_layer("MobileNetV3Small")
    assert base.trainable is False
    assert not base.trainable_weights
    assert len(model.trainable_weights) == 2
    assert len(model.layers) == 3
    rescaling = base.layers[1]
    pixels = np.array([0, 255], dtype=np.uint8)
    np.testing.assert_allclose(rescaling(pixels).numpy(), [-1, 1])
