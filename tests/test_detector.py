# Test per src/detector.py
# Verifico che il detector restituisca una lista (anche su frame vuoto/nero)
# e che la struttura dati Detection abbia i campi corretti.
import numpy as np
from src.detector import VehicleDetector, Detection


def test_detector_returns_list():
    # Su un frame completamente nero YOLOv8 non rileva nulla, ma deve tornare una lista
    detector = VehicleDetector()
    frame    = np.zeros((640, 640, 3), dtype=np.uint8)
    results  = detector.detect(frame)
    assert isinstance(results, list)


def test_detection_has_required_fields():
    # Verifico che il dataclass Detection si costruisca correttamente
    # e che i campi siano accessibili con i valori passati
    d = Detection(bbox=(10, 20, 100, 200), confidence=0.9, class_name="car")
    assert d.bbox       == (10, 20, 100, 200)
    assert d.confidence == 0.9
    assert d.class_name == "car"
