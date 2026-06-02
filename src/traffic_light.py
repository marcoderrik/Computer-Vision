# Logica del semaforo adattivo.
# Assegna il verde alla corsia con più veicoli fermi in coda.
from enum import Enum
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class LightState(Enum):
    GREEN = "green"
    RED   = "red"


class TrafficLightController:
    """Semaforo che reagisce al traffico corrente invece di usare tempi fissi.

    Algoritmo: ad ogni frame assegno il verde alla corsia più affollata.
    Però non cambio subito — aspetto almeno `min_green_frames` frame dall'ultimo
    cambio, altrimenti il semaforo cambierebbe ogni frame e non avrebbe senso.

    È un approccio "greedy" (sceglie sempre la soluzione migliore al momento
    senza pianificazione a lungo termine). Un sistema reale userebbe algoritmi
    più sofisticati, ma per questo progetto è sufficiente e comprensibile.

    min_green_frames=90 a 30fps ≈ 3 secondi di verde minimo.
    """

    def __init__(self, zone_names: List[str], min_green_frames: int = 60):
        self._zone_names      = zone_names
        self._min_green_frames = min_green_frames
        self._current_green:  Optional[str] = None   # corsia attualmente verde
        self._green_since:    int = 0                  # frame in cui è scattato il verde

        # Stato iniziale: tutte le corsie rosse (nessun verde attivo)
        self._state: Dict[str, LightState] = {z: LightState.RED for z in zone_names}

    def update(self, counts: Dict[str, int], frame_number: int) -> Dict[str, LightState]:
        """Aggiorna lo stato semaforico in base ai conteggi delle code.

        Restituisce il dizionario {nome_zona: LightState} aggiornato.
        """
        if not counts:
            return self._state  # nessun dato, non cambio nulla

        # Trovo la corsia con il conteggio più alto nel frame corrente
        busiest       = max(counts, key=counts.get)
        frames_elapsed = frame_number - self._green_since

        # Condizioni per cambiare il verde:
        # 1. Primo avvio (nessun verde attivo) OPPURE
        # 2. La corsia più affollata è cambiata E il tempo minimo è trascorso
        should_switch = (
            self._current_green is None
            or (busiest != self._current_green and frames_elapsed >= self._min_green_frames)
        )

        if should_switch:
            self._current_green = busiest
            self._green_since   = frame_number  # aggiorno il timer

        # Aggiorno il dizionario degli stati: verde solo per la corsia corrente
        self._state = {
            zone: (LightState.GREEN if zone == self._current_green else LightState.RED)
            for zone in self._zone_names
        }
        return self._state

    def draw_lights(
        self,
        frame:     np.ndarray,
        state:     Dict[str, LightState],
        positions: Dict[str, Tuple[int, int]],
    ) -> np.ndarray:
        """Disegna i cerchi semaforo sul frame alle posizioni indicate."""
        for zone, light in state.items():
            if zone not in positions:
                continue  # posizione non definita in config.py per questa zona
            x, y = positions[zone]

            # Verde puro = (0, 255, 0) in BGR; rosso puro = (0, 0, 255)
            color = (0, 255, 0) if light == LightState.GREEN else (0, 0, 255)
            cv2.circle(frame, (x, y), 20, color, -1)  # -1 = cerchio pieno

            # Nome della zona sopra al cerchio
            cv2.putText(
                frame, zone, (x - 30, y - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )
        return frame
