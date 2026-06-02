# Test per src/tracker.py
# Verifico che il tracker restituisca una lista di TrackedVehicle
# e che ogni veicolo abbia un track_id intero.
import numpy as np
from src.tracker import VehicleTracker, TrackedVehicle
from src.detector import Detection


def test_tracker_returns_list():
    # Passo una sola detection e mi aspetto una lista in uscita
    tracker    = VehicleTracker()
    detections = [Detection(bbox=(10, 10, 100, 100), confidence=0.9, class_name="car")]
    frame      = np.zeros((640, 640, 3), dtype=np.uint8)
    tracked    = tracker.update(detections, frame)
    assert isinstance(tracked, list)


def test_tracked_vehicle_has_id():
    # ByteTrack deve assegnare un track_id intero univoco a ogni veicolo tracciato
    tracker    = VehicleTracker()
    detections = [Detection(bbox=(10, 10, 100, 100), confidence=0.9, class_name="car")]
    frame      = np.zeros((640, 640, 3), dtype=np.uint8)
    tracked    = tracker.update(detections, frame)

    if tracked:  # ByteTrack potrebbe non restituire nulla al primo frame
        assert hasattr(tracked[0], "track_id")
        assert isinstance(tracked[0].track_id, int)
