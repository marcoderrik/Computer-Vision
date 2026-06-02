# Modulo 4 — Analisi del movimento basata su traiettoria.
# Distingue i veicoli fermi in coda da quelli che stanno attraversando l'incrocio.
from collections import defaultdict, deque
from typing import Dict, List
import numpy as np

from src.tracker import TrackedVehicle


class MotionAnalyzer:
    """Classifica ogni veicolo come fermo (True) o in movimento (False).

    Approccio: per ogni veicolo tengo in memoria le ultime `history_len` posizioni
    del centroide. Se lo spostamento massimo rispetto alla prima posizione della
    finestra è sotto `stopped_threshold` pixel, il veicolo è fermo.

    Perché il centroide?
    Il centro del bounding box è più stabile degli angoli: piccole variazioni
    nella detection (il rettangolo si allarga/restringe leggermente) influenzano
    poco il centro ma molto di più gli angoli.

    Soglie di default calibrate sul video 640×360 a 30fps:
    - history_len=10 → 0.33 secondi di osservazione
    - stopped_threshold=8px → copre il "jitter" naturale della detection
      (anche un veicolo fermo genera bbox leggermente diverse frame per frame)
    """

    def __init__(self, history_len: int = 10, stopped_threshold: float = 8.0):
        # defaultdict crea automaticamente una deque vuota per ogni nuovo track_id
        # senza bisogno di controllare se la chiave esiste già
        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history_len))
        self._history_len = history_len
        self._threshold   = stopped_threshold

    def update(self, vehicles: List[TrackedVehicle]) -> Dict[int, bool]:
        """Aggiorna la storia e restituisce {track_id: is_stopped} per i veicoli attivi."""
        active_ids = set()
        states: Dict[int, bool] = {}

        for v in vehicles:
            # Calcolo il centroide del bounding box
            cx = (v.bbox[0] + v.bbox[2]) // 2
            cy = (v.bbox[1] + v.bbox[3]) // 2
            self._history[v.track_id].append((cx, cy))
            active_ids.add(v.track_id)

            history = self._history[v.track_id]

            if len(history) < self._history_len:
                # Non ho ancora abbastanza storia per decidere:
                # considero il veicolo in movimento (scelta conservativa,
                # evita di contare falsi positivi nelle prime frame)
                states[v.track_id] = False
            else:
                # pts ha forma (history_len, 2) — ogni riga è (cx, cy) di un frame
                pts = np.array(history, dtype=np.float32)

                # Distanza euclidea di ogni punto dal punto iniziale della finestra
                # np.linalg.norm con axis=1 calcola la norma riga per riga
                max_disp = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))

                # Se lo spostamento massimo è piccolo → veicolo fermo
                states[v.track_id] = max_disp < self._threshold

        # Rimuovo le storie dei veicoli che non appaiono più nel frame corrente.
        # Senza questa pulizia, la memoria crescerebbe indefinitamente nel tempo.
        for tid in list(self._history):
            if tid not in active_ids:
                del self._history[tid]

        return states
