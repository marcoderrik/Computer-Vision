# Modulo 2 & 3 — Classificatore classico: HOG + SVM.
# Serve come baseline per confrontare l'approccio tradizionale con YOLOv8.
import pickle
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """Estrae il feature vector HOG da un'immagine.

    HOG (Histogram of Oriented Gradients, Dalal & Triggs 2005) descrive la forma
    degli oggetti misurando come cambiano le intensità dei pixel (gradienti) in
    piccole celle locali. Ai bordi degli oggetti i gradienti sono alti.

    Parametri scelti (standard per vehicle detection):
    - orientations=9: 9 direzioni angolari da 0° a 180°
    - pixels_per_cell=(8,8): celle di 8×8 pixel su immagine 64×64 → 64 celle totali
    - cells_per_block=(2,2): normalizzazione su blocchi 2×2 celle per compensare
      variazioni di illuminazione locale
    - block_norm="L2-Hys": normalizzazione L2 con clipping — più robusta della semplice L2

    Dimensione del vettore risultante: 9 × (2×2) × 7 × 7 = 1764 valori per immagine
    """
    # Converto in scala di grigi se l'immagine è a colori (HOG lavora sull'intensità)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # Resize a 64×64: formato standard per classificazione di veicoli su patch
    resized = cv2.resize(gray, (64, 64))

    features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return features  # array 1D di 1764 float


class ClassicalDetector:
    """Classificatore binario veicolo/non-veicolo usando HOG + LinearSVC.

    Uso sklearn Pipeline per concatenare i due passi (scaling + classificazione)
    come un'unica operazione. Il vantaggio è che durante il training lo scaler
    viene fittato solo sui dati di training, evitando il data leakage in validazione.

    Perché StandardScaler?
    Le 1764 feature HOG possono avere scale molto diverse. SVM è sensibile alla scala
    delle feature, quindi standardizzare (media=0, std=1) è fondamentale.

    Perché LinearSVC con C=0.01?
    C piccolo = forte regolarizzazione → meno rischio di overfitting su un dataset
    bilanciato come il nostro (~8800 veicoli + ~8800 non-veicoli).
    Il kernel lineare è sufficiente perché lo spazio HOG è già ben separabile.
    """

    def __init__(self):
        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),             # normalizzazione feature
            ("svm",    LinearSVC(C=0.01, max_iter=5000)),  # classificatore lineare
        ])

    def fit(self, images: list, labels: list) -> None:
        """Addestra il modello. labels: 1=veicolo, 0=non-veicolo."""
        # Estraggo le feature da tutte le immagini prima di fare il fit
        features = np.array([extract_hog_features(img) for img in images])
        self._pipeline.fit(features, labels)

    def predict(self, image: np.ndarray) -> int:
        """Classifica una singola immagine. Restituisce 1 (veicolo) o 0 (non-veicolo)."""
        # reshape(1,-1) perché sklearn si aspetta una matrice 2D anche per un solo campione
        features = extract_hog_features(image).reshape(1, -1)
        return int(self._pipeline.predict(features)[0])

    def save(self, path: str) -> None:
        """Serializza il modello addestrato su disco con pickle."""
        with open(path, "wb") as f:
            pickle.dump(self._pipeline, f)

    def load(self, path: str) -> None:
        """Carica un modello precedentemente salvato."""
        with open(path, "rb") as f:
            self._pipeline = pickle.load(f)
