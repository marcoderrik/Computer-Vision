# Modulo 3 — Metriche di valutazione per il classificatore e il detector.
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def compute_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """Calcola l'Intersection over Union (IoU) tra due bounding box.

    IoU = Area dell'intersezione / Area dell'unione

    È la metrica standard per giudicare la qualità di una bounding box.
    Un IoU > 0.5 è considerato accettabile (standard PASCAL VOC);
    nel nostro caso lo uso per misurare la *stabilità temporale* del tracker:
    se le bbox dello stesso veicolo in due frame consecutivi hanno IoU ≈ 0.95,
    il tracking è molto stabile.
    """
    # Calcolo le coordinate del rettangolo di intersezione
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # max(0, ...) gestisce il caso in cui i rettangoli non si sovrappongono
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection  # formula: |A ∪ B| = |A| + |B| - |A ∩ B|

    return intersection / union if union > 0 else 0.0  # evito divisione per zero


def plot_confusion_matrix(
    y_true: List[int], y_pred: List[int], labels: List[str], save_path: str = None
) -> None:
    """Visualizza la confusion matrix per il classificatore HOG+SVM.

    La diagonale contiene le predizioni corrette (TP e TN).
    Gli elementi fuori diagonale sono gli errori: FP (falsi positivi) e FN (falsi negativi).
    Mostrare la confusion matrix è utile per capire se il modello sbaglia
    più spesso in una direzione (es. classifica veicoli come non-veicoli).
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))

    # annot=True mostra i valori numerici in ogni cella; fmt="d" = formato intero
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.title("Confusion Matrix - HOG+SVM")
    plt.ylabel("Valore reale")
    plt.xlabel("Valore predetto")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def print_classification_report(y_true: List[int], y_pred: List[int], labels: List[str]) -> None:
    """Stampa precision, recall e F1-score per ogni classe.

    F1 = 2 * (precision * recall) / (precision + recall) — è la media armonica
    dei due e bilancia i due tipi di errore. È la metrica più indicativa
    quando il dataset è bilanciato (50% veicoli, 50% non-veicoli come il nostro).
    """
    print(classification_report(y_true, y_pred, target_names=labels))


def plot_queue_over_time(queue_history: Dict[str, List[int]], save_path: str = None) -> None:
    """Grafico temporale dei veicoli fermi in coda per ogni corsia.

    Mostra come varia la coda nel tempo per ciascuna direzione dell'incrocio.
    Permette di verificare visivamente che il semaforo adattivo risponda ai picchi:
    quando la corsia sud è la più affollata dovrebbe prevalere il verde su quella corsia.
    """
    plt.figure(figsize=(12, 5))

    # Una linea per ogni corsia, etichettata con il nome della zona
    for zone, counts in queue_history.items():
        plt.plot(counts, label=zone)

    plt.xlabel("Frame")
    plt.ylabel("Veicoli fermi in coda")
    plt.title("Lunghezza coda per corsia nel tempo (solo veicoli fermi)")
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
