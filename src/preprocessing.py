# Modulo 1 — Image Processing Fundamentals
# Operazioni applicate ad ogni frame prima di passarlo al detector.
import cv2
import numpy as np


def resize_frame(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """Ridimensiona il frame a `width` pixel di larghezza mantenendo l'aspect ratio.

    Uso INTER_LINEAR perché fa una media pesata dei pixel vicini:
    è più accurato del nearest-neighbor ma molto più veloce del bicubico.
    640px è la larghezza nativa di YOLOv8, quindi usarla evita distorsioni nel detector.
    """
    h, w   = frame.shape[:2]
    scale  = width / w          # fattore di scala calcolato sulla larghezza
    new_h  = int(h * scale)     # altezza proporzionale
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_LINEAR)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Converte i valori dei pixel da [0, 255] interi a [0.0, 1.0] float32.

    Utile quando si passa il frame a un modello che si aspetta valori normalizzati.
    Nota: YOLOv8 fa la normalizzazione internamente, quindi questa funzione
    serve principalmente per il classificatore HOG o per visualizzazioni.
    """
    return (frame / 255.0).astype(np.float32)


class BackgroundSubtractor:
    """Sottrazione dello sfondo tramite Mixture of Gaussians (MOG2).

    L'idea: su una telecamera fissa, il fondo (asfalto, marciapiede) è costante.
    MOG2 impara il modello dello sfondo osservando molti frame e poi segnala
    i pixel che si discostano da quel modello (ovvero i veicoli in movimento).

    Parametri scelti:
    - history=500: usa gli ultimi 500 frame per aggiornare il modello
    - varThreshold=50: quanto deve variare un pixel per essere classificato foreground
    - detectShadows=False: disabilito il rilevamento delle ombre per velocità
      (le ombre ci darebbero falsi positivi nei conteggi)
    """

    def __init__(self):
        # createBackgroundSubtractorMOG2 è la funzione OpenCV per MOG2
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Restituisce la maschera binaria: 255 dove c'è movimento, 0 dove c'è sfondo."""
        return self._mog.apply(frame)
