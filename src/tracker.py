# Modulo 4 — Video Analysis / Multi-Object Tracking
# ByteTrack associa le detection di ogni frame agli stessi veicoli dei frame precedenti,
# assegnando un track_id univoco persistente a ciascun veicolo.
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import supervision as sv
from src.detector import Detection


@dataclass
class TrackedVehicle:
    """Veicolo con ID persistente attraverso i frame.

    track_id non cambia finché il veicolo è visibile (e anche per qualche frame
    dopo un'occlusione, grazie al filtro di Kalman interno di ByteTrack).
    """
    track_id:   int
    bbox:       Tuple[int, int, int, int]  # posizione aggiornata nel frame corrente
    class_name: str
    confidence: float


class VehicleTracker:
    """Wrapper attorno a ByteTrack della libreria supervision.

    Il problema che risolve: ogni frame produce una lista di bounding box indipendente.
    Senza un tracker, non so se il rettangolo #3 al frame 50 è lo stesso veicolo
    del rettangolo #7 al frame 49. ByteTrack lo capisce usando:
    - IoU (Intersection over Union) per confrontare le posizioni tra frame
    - Filtro di Kalman per predire dove sarà un veicolo nel frame successivo
      (utile quando il veicolo è momentaneamente coperto da qualcosa)

    ByteTrack migliora il classico SORT usando anche le detection a bassa
    confidenza per mantenere vivi i track durante le occlusioni.
    """

    def __init__(self):
        self._tracker = sv.ByteTrack()

    def update(self, detections: List[Detection], frame: np.ndarray) -> List[TrackedVehicle]:
        """Aggiorna il tracker e restituisce i veicoli con ID univoco per il frame corrente."""
        if not detections:
            return []  # nessun veicolo rilevato, ByteTrack non ha nulla da fare

        # ── Conversione al formato richiesto da supervision ──────────────────
        # sv.Detections vuole array numpy con shape (N, 4) per le bbox
        xyxy       = np.array([d.bbox for d in detections], dtype=np.float32)
        confidence = np.array([d.confidence for d in detections], dtype=np.float32)

        # class_id non è usato dal tracker, metto 0 come placeholder
        class_ids = np.zeros(len(detections), dtype=int)

        sv_detections = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_ids)

        # ByteTrack aggiorna lo stato interno e assegna/aggiorna i tracker_id
        tracked = self._tracker.update_with_detections(sv_detections)

        # ── Ricostruzione della lista TrackedVehicle ─────────────────────────
        result = []
        for i in range(len(tracked)):
            x1, y1, x2, y2 = map(int, tracked.xyxy[i])
            result.append(TrackedVehicle(
                track_id=int(tracked.tracker_id[i]),
                bbox=(x1, y1, x2, y2),
                # Se i indici non corrispondono perfettamente uso "car" come fallback
                class_name=detections[i].class_name if i < len(detections) else "car",
                confidence=float(tracked.confidence[i]),
            ))
        return result
