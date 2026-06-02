# Modulo 1 & 4 — Heatmap di densità del traffico.
# Accumula le posizioni dei veicoli nel tempo e le mostra come una mappa colorata.
from typing import Tuple
import numpy as np
import cv2


class HeatmapAccumulator:
    """Mappa di calore che si aggiorna in tempo reale con le posizioni dei veicoli.

    Ogni volta che rilevo un veicolo, incremento il valore del pixel nel punto
    corrispondente al suo centro. La mappa mostra quindi dove si concentrano
    i veicoli nel video.

    Il "decay" esponenziale fa sì che i contributi vecchi si affievoliscano:
    moltiplicare per 0.98 ogni frame significa che dopo ~35 frame un veicolo
    ha contribuito solo al 50% rispetto al momento in cui è stato rilevato.
    Così la heatmap riflette il traffico *recente*, non quello di tutto il video.
    """

    def __init__(self, frame_shape: Tuple[int, int], decay: float = 0.98):
        # float32 per accumulare somme senza saturare (a differenza di uint8)
        self._map   = np.zeros(frame_shape, dtype=np.float32)
        self._decay = decay

    def add_vehicle(self, bbox: Tuple[int, int, int, int]) -> None:
        """Incrementa il pixel corrispondente al centroide del bounding box."""
        x1, y1, x2, y2 = bbox

        # Centroide del bbox — calcolo coordinate e le clamp ai bordi della mappa
        cy = min((y1 + y2) // 2, self._map.shape[0] - 1)
        cx = min((x1 + x2) // 2, self._map.shape[1] - 1)

        self._map[cy, cx] += 1.0  # incremento il "calore" in quel punto

    def tick(self) -> None:
        """Applica il decay esponenziale. Da chiamare una volta per frame.

        Moltiplica ogni valore della mappa per 0.98, facendo "raffreddare" le zone
        meno frequentate di recente. Equivale a un filtro passa-basso temporale.
        """
        self._map *= self._decay

    def get_heatmap(self) -> np.ndarray:
        """Restituisce una copia grezza della mappa float32."""
        return self._map.copy()

    def overlay(self, frame: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """Sovrappone la heatmap colorata al frame originale.

        Pipeline di visualizzazione:
        1. Normalizzazione [0, max] → [0, 255] per usare tutta la scala di grigi
        2. GaussianBlur 31×31: trasforma i punti discreti in macchie morbide
           (kernel grande perché le auto sono larghe ~50-100 pixel)
        3. applyColorMap(JET): mappa grigi → colori (blu=basso, rosso=alto)
        4. addWeighted: blend lineare heatmap/frame (alpha=0.3 per non coprire le bbox)
        """
        if self._map.max() == 0:
            return frame  # mappa ancora vuota, non sovrappongo nulla

        # Normalizzo su [0, 255] rispetto al valore massimo corrente
        normalized = (self._map / self._map.max() * 255).astype(np.uint8)

        # Blur gaussiano per ammorbidire i picchi puntiformi
        blurred = cv2.GaussianBlur(normalized, (31, 31), 0)

        # Colormap JET: blu→ciano→verde→giallo→rosso per densità crescente
        colored = cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

        # Blend: 30% heatmap + 70% frame originale
        return cv2.addWeighted(colored, alpha, frame, 1 - alpha, 0)
