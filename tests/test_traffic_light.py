# Test per src/traffic_light.py
# Verifico che il verde venga assegnato alla corsia più affollata
# e che la durata minima del verde venga rispettata.
from src.traffic_light import TrafficLightController, LightState


def test_green_assigned_to_busiest_lane():
    # "north" ha 5 veicoli, le altre meno → deve ricevere il verde
    controller = TrafficLightController(zone_names=["north", "south", "east", "west"])
    counts     = {"north": 5, "south": 1, "east": 2, "west": 0}
    state      = controller.update(counts, frame_number=0)
    assert state["north"] == LightState.GREEN
    assert state["south"] == LightState.RED


def test_minimum_green_duration_respected():
    # "north" ottiene il verde al frame 0.
    # Al frame 10, "south" ha più veicoli ma sono passati solo 10 frame < min=30.
    # Il verde deve rimanere su "north" finché non scade il tempo minimo.
    controller = TrafficLightController(zone_names=["north", "south"], min_green_frames=30)

    counts1 = {"north": 5, "south": 1}
    controller.update(counts1, frame_number=0)   # north ottiene il verde

    counts2 = {"north": 0, "south": 10}
    state2  = controller.update(counts2, frame_number=10)  # solo 10 frame trascorsi

    # Il verde non deve cambiare prima di min_green_frames=30
    assert state2["north"] == LightState.GREEN
