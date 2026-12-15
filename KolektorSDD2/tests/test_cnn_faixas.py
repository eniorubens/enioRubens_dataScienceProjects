import numpy as np
import keras
from PIL import Image

from kolektorsdd2.cnn_faixas import (
    IMAGE_SIZE,
    STRIP_HEIGHT,
    STRIP_TOPS,
    STRIP_WIDTH,
    build_model,
    faixas_sobrepostas,
)


def test_faixas_sobrepostas_shape_dtype_and_overlap():
    height, width = IMAGE_SIZE[1], IMAGE_SIZE[0]
    rows = np.arange(height, dtype=np.uint8)[:, None]
    image_array = np.broadcast_to(rows[:, :, None], (height, width, 3)).copy()
    image = Image.fromarray(image_array, mode="RGB")

    strips = faixas_sobrepostas(image)

    assert strips.shape == (3, STRIP_HEIGHT, STRIP_WIDTH, 3)
    assert strips.dtype == np.uint8
    assert STRIP_TOPS == (0, 184, 368)
    assert STRIP_HEIGHT - (STRIP_TOPS[1] - STRIP_TOPS[0]) == 72
    assert STRIP_HEIGHT - (STRIP_TOPS[2] - STRIP_TOPS[1]) == 72
    assert np.array_equal(strips[0, 184:], strips[1, :72])
    assert np.array_equal(strips[1, 184:], strips[2, :72])
    assert np.array_equal(strips[:, :, 0, 0], np.stack([rows[top : top + STRIP_HEIGHT, 0] for top in STRIP_TOPS]))


def test_model_max_matches_manual_strips_and_safe_reload(tmp_path):
    model = build_model()
    batches = np.random.default_rng(19).integers(
        0, 256, size=(2, 3, STRIP_HEIGHT, STRIP_WIDTH, 3), dtype=np.uint8
    )
    actual = model.predict(batches, verbose=0)
    shared_cnn = next(layer.layer for layer in model.layers if layer.__class__.__name__ == "TimeDistributed")
    flattened = batches.reshape((-1, STRIP_HEIGHT, STRIP_WIDTH, 3))
    per_strip = shared_cnn.predict(flattened, verbose=0).reshape(2, 3, 1)
    assert np.allclose(actual, per_strip.max(axis=1), rtol=1e-6, atol=1e-6)

    path = tmp_path / "faixas.keras"
    model.save(path)
    restored = keras.models.load_model(path, compile=False)
    assert np.allclose(actual, restored.predict(batches, verbose=0), rtol=1e-6, atol=1e-6)
