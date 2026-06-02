# Modulo 4 — Object Detection
# Rilevamento veicoli tramite YOLOv8n (detector one-stage pre-addestrato su COCO).
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from ultralytics import YOLO

# Le 80 classi COCO includono anche persone, biciclette, semafori, ecc.
# Filtro solo le classi che ci interessano per il conteggio del traffico.
# In questo modo posso tenere la soglia di confidenza bassa (0.35) senza
# raccogliere falsi positivi da pedoni o altri oggetti non-veicolo.
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


@dataclass
class Detection:
    """Risultato di una singola detection per un veicolo in un frame.

    bbox: bounding box (x1, y1, x2, y2) in pixel sul frame 640px.
          (x1,y1) è l'angolo in alto a sinistra, (x2,y2) in basso a destra.
    """
    bbox:       Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float                       # punteggio di confidenza [0.0, 1.0]
    class_name: str                         # "car", "truck", "bus", "motorcycle"


class VehicleDetector:
    """Wrapper attorno a YOLOv8n che filtra i risultati per le sole classi veicolo.

    Ho scelto la versione "nano" (n) perché è la più veloce su CPU.
    Le versioni più grandi (s, m, l, x) hanno mAP migliore ma sarebbero
    troppo lente per elaborare video in tempo reale senza GPU.

    YOLOv8 è un detector "one-stage": analizza l'immagine una sola volta
    e produce direttamente le bounding box con le classi. I detector "two-stage"
    come Faster R-CNN prima propongono regioni candidate e poi le classificano —
    più precisi ma molto più lenti.
    """

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.4):
        # ultralytics scarica automaticamente il modello se non è presente nella directory
        self._model      = YOLO(model_path)
        self._confidence = confidence

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Esegue la detection su un frame e restituisce solo le detection di veicoli."""
        # verbose=False disabilita la stampa delle statistiche ad ogni inferenza
        results = self._model(frame, verbose=False)[0]  # [0] perché passiamo un solo frame

        detections = []
        for box in results.boxes:
            # results.names è il dizionario {id: nome_classe} del modello COCO
            class_name = results.names[int(box.cls)]

            # Scarto subito le classi non-veicolo (es. "person", "traffic light")
            if class_name not in VEHICLE_CLASSES:
                continue

            # Scarto le detection con bassa confidenza
            conf = float(box.conf)
            if conf < self._confidence:
                continue

            # box.xyxy[0] contiene le coordinate assolute in pixel (non normalizzate a [0,1])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                class_name=class_name,
            ))

        return detections
