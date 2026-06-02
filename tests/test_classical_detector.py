# Test per src/classical_detector.py
# Verifico che l'estrazione HOG produca un vettore 1D non vuoto
# e che il classificatore restituisca un'etichetta valida dopo il training.
import numpy as np
from src.classical_detector import extract_hog_features, ClassicalDetector


def test_hog_features_shape():
    # HOG su un'immagine 64×64 deve produrre un vettore 1D di 1764 elementi
    # (9 orientations × 4 cells_per_block × 7×7 blocchi = 1764)
    img      = np.zeros((64, 64, 3), dtype=np.uint8)
    features = extract_hog_features(img)
    assert features.ndim == 1      # deve essere un vettore 1D
    assert features.shape[0] > 0   # non deve essere vuoto


def test_classical_detector_predict_returns_label():
    # Addestro il classificatore con 2 immagini minime (una nera, una bianca)
    # e verifico che predict restituisca 0 o 1 (le due classi possibili).
    detector = ClassicalDetector()
    detector.fit(
        images=[
            np.zeros((64, 64, 3),  dtype=np.uint8),        # immagine nera → label 0
            np.full((64, 64, 3), 255, dtype=np.uint8),      # immagine bianca → label 1
        ],
        labels=[0, 1],
    )
    label = detector.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert label in [0, 1]  # deve essere una delle due classi di training
