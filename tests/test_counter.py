# Test per src/counter.py
# Verifico che il counter conti correttamente i veicoli assegnati a una zona
# e che i contatori si resettino ad ogni aggiornamento.
from src.counter import LaneCounter
from src.tracker import TrackedVehicle


def test_counter_counts_vehicles_in_zone():
    # Due veicoli nella zona "north" → il contatore deve valere 2
    counter  = LaneCounter(zone_names=["north", "south"])
    vehicles = [
        TrackedVehicle(track_id=1, bbox=(10, 10, 50, 50), class_name="car", confidence=0.9),
        TrackedVehicle(track_id=2, bbox=(10, 10, 50, 50), class_name="car", confidence=0.9),
    ]
    zone_assignments = {1: "north", 2: "north"}
    counter.update(vehicles, zone_assignments)
    counts = counter.get_counts()
    assert counts["north"] == 2  # entrambi nella stessa zona
    assert counts["south"] == 0  # zona vuota


def test_counter_resets_between_updates():
    # Dopo un secondo update con lista vuota il contatore deve tornare a zero.
    # Questo è il comportamento corretto: il conteggio è istantaneo, non cumulativo.
    counter  = LaneCounter(zone_names=["north"])
    vehicles = [TrackedVehicle(track_id=1, bbox=(0, 0, 10, 10), class_name="car", confidence=0.9)]
    counter.update(vehicles, {1: "north"})   # primo frame: count=1
    counter.update([], {})                   # secondo frame: nessun veicolo
    assert counter.get_counts()["north"] == 0  # deve essere 0, non 1
