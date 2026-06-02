# Test per src/preprocessing.py
# Verifico che il resize mantenga le proporzioni, che normalize produca float32
# nel range corretto, e che MOG2 restituisca una maschera del formato giusto.
import numpy as np
from src.preprocessing import resize_frame, normalize_frame, BackgroundSubtractor


def test_resize_frame_output_shape():
    # Frame 720p (1280×720) → deve diventare 640×360 dopo il resize a width=640
    frame  = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = resize_frame(frame, width=640)
    assert result.shape == (360, 640, 3)


def test_normalize_frame_range():
    # Un frame con tutti i pixel a 128 → normalizzato deve avere valori in [0, 1]
    frame  = np.full((64, 64, 3), 128, dtype=np.uint8)
    result = normalize_frame(frame)
    assert result.dtype == np.float32
    assert 0.0 <= result.min() and result.max() <= 1.0


def test_background_subtractor_returns_mask():
    # MOG2 deve restituire una maschera 2D (grayscale) della stessa dimensione del frame
    sub   = BackgroundSubtractor()
    frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    mask  = sub.apply(frame)
    assert mask.shape == (360, 640)   # deve essere 2D, non 3D
    assert mask.dtype == np.uint8     # maschera binaria 0/255
