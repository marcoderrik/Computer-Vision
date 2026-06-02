# Test per src/motion.py
# Verifico la logica di classificazione fermo/in-movimento e la pulizia della memoria.
from src.motion import MotionAnalyzer
from src.tracker import TrackedVehicle


def _vehicle(track_id: int, cx: int, cy: int) -> TrackedVehicle:
    """Helper che crea un TrackedVehicle dalla posizione del centroide."""
    # Il bbox è costruito in modo che il centroide sia esattamente (cx, cy)
    return TrackedVehicle(track_id=track_id, bbox=(cx - 10, cy - 10, cx + 10, cy + 10),
                          class_name="car", confidence=0.9)


def test_not_enough_history_is_moving():
    # Con meno di history_len frame di storia il veicolo è classificato "in movimento"
    # (comportamento conservativo per evitare falsi positivi)
    analyzer = MotionAnalyzer(history_len=5, stopped_threshold=8.0)
    v = _vehicle(1, 100, 100)
    for _ in range(4):  # 4 frame < history_len=5
        states = analyzer.update([v])
    assert states[1] is False  # non ancora classificabile come fermo


def test_stationary_vehicle_classified_stopped():
    # Veicolo che rimane alla stessa posizione per history_len frame → deve essere "fermo"
    analyzer = MotionAnalyzer(history_len=5, stopped_threshold=8.0)
    v = _vehicle(1, 100, 100)
    for _ in range(5):  # esattamente history_len frame
        states = analyzer.update([v])
    assert states[1] is True  # spostamento = 0 < soglia 8px → fermo


def test_moving_vehicle_classified_moving():
    # Veicolo che si sposta di 10px per frame → spostamento totale >> soglia → in movimento
    analyzer = MotionAnalyzer(history_len=5, stopped_threshold=8.0)
    for frame in range(5):
        v = _vehicle(1, 100 + frame * 10, 100)  # si muove di 10px verso destra ogni frame
        states = analyzer.update([v])
    assert states[1] is False  # spostamento massimo = 40px >> 8px → in movimento


def test_stale_track_pruned():
    # Quando un veicolo sparisce dal frame la sua storia deve essere rimossa dalla memoria
    analyzer = MotionAnalyzer(history_len=5, stopped_threshold=8.0)
    v = _vehicle(1, 100, 100)
    analyzer.update([v])        # primo frame: track 1 viene aggiunto
    analyzer.update([])         # frame vuoto: track 1 non è più attivo
    assert 1 not in analyzer._history  # la storia deve essere stata pulita


def test_motion_states_filter_counter():
    # Verifica l'integrazione tra MotionAnalyzer e LaneCounter:
    # se due veicoli sono nella stessa zona ma solo uno è fermo,
    # il counter deve contare solo quello fermo.
    from src.counter import LaneCounter
    counter   = LaneCounter(zone_names=["north"])
    vehicles  = [
        TrackedVehicle(track_id=1, bbox=(10, 10, 50, 50), class_name="car", confidence=0.9),
        TrackedVehicle(track_id=2, bbox=(10, 10, 50, 50), class_name="car", confidence=0.9),
    ]
    zone_assignments = {1: "north", 2: "north"}
    motion_states    = {1: True, 2: False}  # id=1 fermo, id=2 in movimento
    counter.update(vehicles, zone_assignments, motion_states)
    assert counter.get_counts()["north"] == 1  # solo il veicolo fermo deve essere contato
