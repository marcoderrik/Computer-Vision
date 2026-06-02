# Test per src/heatmap.py
# Verifico che l'accumulo dei veicoli incrementi la mappa nel punto corretto
# e che l'overlay mantenga le dimensioni del frame originale.
import numpy as np
from src.heatmap import HeatmapAccumulator


def test_heatmap_accumulates_positions():
    # Aggiungo un veicolo con centroide a (20, 20) e verifico che il pixel corrispondente
    # sia incrementato (vale > 0) nella mappa interna.
    acc  = HeatmapAccumulator(frame_shape=(100, 100))
    acc.add_vehicle(bbox=(10, 10, 30, 30))  # centroide = (20, 20)
    heatmap = acc.get_heatmap()
    assert heatmap.shape == (100, 100)
    assert heatmap[20, 20] > 0  # il pixel nel centroide deve essere stato incrementato


def test_heatmap_overlay_same_shape_as_frame():
    # L'immagine risultante dal blend heatmap+frame deve avere le stesse dimensioni
    # del frame originale (3 canali BGR, stessa altezza e larghezza)
    acc   = HeatmapAccumulator(frame_shape=(100, 100))
    acc.add_vehicle(bbox=(10, 10, 30, 30))
    frame   = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay = acc.overlay(frame)
    assert overlay.shape == frame.shape  # deve rimanere (100, 100, 3)
