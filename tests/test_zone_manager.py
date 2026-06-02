# Test per src/zone_manager.py
# Verifico che contains_center riconosca correttamente punti dentro e fuori il poligono,
# e che ZoneManager assegni la zona giusta in base alla posizione del centroide.
import numpy as np
from src.zone_manager import Zone, ZoneManager


def test_zone_contains_point_inside():
    # Bbox con centroide a (30, 30) → deve essere dentro il quadrato [0,100]×[0,100]
    zone = Zone(name="north", polygon=np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))
    assert zone.contains_center(bbox=(10, 10, 50, 50)) is True


def test_zone_contains_point_outside():
    # Bbox con centroide a (250, 250) → deve essere fuori dal quadrato [0,100]×[0,100]
    zone = Zone(name="north", polygon=np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))
    assert zone.contains_center(bbox=(200, 200, 300, 300)) is False


def test_zone_manager_get_zone_for_vehicle():
    # Zone che coprono metà frame superiore e inferiore:
    # un veicolo nel quadrante in alto deve essere assegnato a "north"
    zones = [
        Zone("north", np.array([[0, 0],   [640, 0],   [640, 360], [0, 360]])),  # metà superiore
        Zone("south", np.array([[0, 360], [640, 360], [640, 720], [0, 720]])),  # metà inferiore
    ]
    manager = ZoneManager(zones)
    assert manager.get_zone(bbox=(100, 100, 200, 200)) == "north"  # centroide a (150, 150)
