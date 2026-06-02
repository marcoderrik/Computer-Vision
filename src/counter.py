# Modulo 3 & 4 — Conteggio veicoli fermi per corsia.
from typing import Dict, List, Optional
from src.tracker import TrackedVehicle


class LaneCounter:
    """Conta quanti veicoli sono fermi in coda in ogni zona nel frame corrente.

    Il conteggio è "istantaneo": si resetta ad ogni frame perché vogliamo sapere
    quanti veicoli stanno aspettando il verde *adesso*, non quanti ne sono passati.

    Se motion_states è fornito, vengono contati solo i veicoli classificati come fermi
    (is_stopped=True). Senza questo filtro un veicolo in transito che attraversa una
    zona verrebbe contato erroneamente come parte della coda.
    """

    def __init__(self, zone_names: List[str]):
        self._zone_names = zone_names
        # Inizializzo i contatori a zero per tutte le zone
        self._counts: Dict[str, int] = {name: 0 for name in zone_names}

    def update(
        self,
        vehicles: List[TrackedVehicle],
        zone_assignments: Dict[int, str],
        motion_states: Dict[int, bool] = None,
    ) -> None:
        """Aggiorna i conteggi per il frame corrente.

        Args:
            vehicles:         lista di tutti i veicoli tracciati nel frame
            zone_assignments: {track_id: nome_zona} — zona in cui si trova ogni veicolo
            motion_states:    {track_id: is_stopped} — None = conta tutti senza filtro
        """
        # Reset dei contatori prima di ricominciare il conteggio del frame corrente
        self._counts = {name: 0 for name in self._zone_names}

        for vehicle in vehicles:
            zone = zone_assignments.get(vehicle.track_id)

            # Salto i veicoli che non sono in nessuna zona monitorata
            if not zone or zone not in self._counts:
                continue

            # Se ho motion_states, conto solo i veicoli fermi
            if motion_states is not None and not motion_states.get(vehicle.track_id, False):
                continue

            self._counts[zone] += 1

    def get_counts(self) -> Dict[str, int]:
        """Restituisce una copia dei conteggi correnti."""
        return dict(self._counts)

    def get_max_zone(self) -> Optional[str]:
        """Restituisce il nome della zona con più veicoli in coda.

        Usato dal TrafficLightController per decidere quale corsia riceve il verde.
        """
        if not self._counts:
            return None
        return max(self._counts, key=self._counts.get)
