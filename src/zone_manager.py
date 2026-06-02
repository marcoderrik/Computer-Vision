# Modulo 2 — Segmentazione spaziale dell'incrocio in zone di interesse (ROI).
# Ogni zona è un poligono che copre una corsia di approccio all'incrocio.
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import cv2


@dataclass
class Zone:
    """Una zona poligonale dell'incrocio (es. corsia nord, corsia sud).

    Uso poligoni invece di semplici rettangoli perché le corsie reali hanno
    una forma trapezoidale per via della prospettiva — un rettangolo
    asse-allineato non si adatta bene ai bordi obliqui delle corsie.
    """
    name:    str
    polygon: np.ndarray  # array di forma (N, 2) con coordinate (x, y) in pixel

    def contains_center(self, bbox: Tuple[int, int, int, int]) -> bool:
        """Ritorna True se il centroide del bbox è dentro questo poligono.

        cv2.pointPolygonTest verifica la posizione di un punto rispetto a un poligono:
        - valore > 0: il punto è all'interno
        - valore = 0: il punto è sul bordo
        - valore < 0: il punto è all'esterno
        Uso >= 0 per includere anche i veicoli esattamente sul bordo.

        Motivo per cui uso il centroide (non l'intera bbox):
        un veicolo che si trova sul confine tra due zone avrebbe la bbox
        in entrambe, ma il centroide appartiene a una sola.
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2  # coordinate x del centro
        cy = (y1 + y2) // 2  # coordinate y del centro

        # pointPolygonTest vuole coordinate float32
        return cv2.pointPolygonTest(self.polygon.astype(np.float32), (cx, cy), False) >= 0

    def draw(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """Disegna la zona con un overlay semitrasparente sul frame.

        Il blending 20% overlay + 80% frame originale rende la zona visibile
        senza coprire i veicoli e le annotazioni che vengono disegnate sopra.
        """
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.polygon], color)  # riempio il poligono
        return cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)  # blend con il frame


class ZoneManager:
    """Gestisce l'insieme delle zone e l'assegnazione dei veicoli."""

    def __init__(self, zones: List[Zone]):
        self._zones = zones

    def get_zone(self, bbox: Tuple[int, int, int, int]) -> Optional[str]:
        """Restituisce il nome della zona che contiene il centroide del bbox.

        Iterazione in ordine: se due zone si sovrappongono, vince la prima
        nell'ordine della lista (nord → sud → est → ovest in config.py).
        """
        for zone in self._zones:
            if zone.contains_center(bbox):
                return zone.name
        return None  # il veicolo non è in nessuna zona monitorata

    def draw_all(self, frame: np.ndarray) -> np.ndarray:
        """Disegna tutte le zone sul frame (ognuna con il colore di default verde)."""
        for zone in self._zones:
            frame = zone.draw(frame)
        return frame

    @property
    def zone_names(self) -> List[str]:
        return [z.name for z in self._zones]
