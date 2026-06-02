"""
Valutazione quantitativa del detector YOLOv8 sul video di test.

Esegue due analisi:
1. Validazione ufficiale su COCO128 → mAP@0.5, mAP@0.5:0.95, Precision, Recall
2. Analisi IoU su frame consecutivi → misura la stabilità del tracking nel tempo

I grafici vengono salvati in data/detection_evaluation.png.

Utilizzo:
    python -m src.evaluate_detection
"""
import sys
import os

# Aggiunge la root del progetto al path per poter importare i moduli src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend non-interattivo (non apre finestre)
import matplotlib.pyplot as plt
from ultralytics import YOLO

from src.preprocessing import resize_frame
from src.detector import VehicleDetector, VEHICLE_CLASSES
from src.evaluation import compute_iou
from config import VIDEO_PATH, FRAME_WIDTH, YOLO_CONFIDENCE


def run_coco_validation():
    """Valida YOLOv8n sul dataset COCO128 e restituisce le metriche ufficiali.

    COCO128 è un sottoinsieme di 128 immagini di COCO con ground truth annotati.
    ultralytics lo scarica automaticamente se non è presente.

    Le metriche restituite:
    - mAP@0.5: soglia IoU = 0.50 (più permissiva, standard PASCAL VOC)
    - mAP@0.5:0.95: media su soglie da 0.50 a 0.95 (più rigorosa, standard COCO)
    """
    print("\n── Validazione YOLOv8n su COCO128 ──")
    model   = YOLO("yolov8n.pt")

    # model.val() esegue l'inferenza su tutto il set di validazione e calcola le metriche
    results  = model.val(data="coco128.yaml", imgsz=640, verbose=False)
    mp       = results.box.mp     # mean precision su tutte le classi
    mr       = results.box.mr     # mean recall su tutte le classi
    map50    = results.box.map50  # mAP@0.5
    map50_95 = results.box.map    # mAP@0.5:0.95

    print(f"  Precision:      {mp:.3f}")
    print(f"  Recall:         {mr:.3f}")
    print(f"  mAP@0.5:        {map50:.3f}")
    print(f"  mAP@0.5:0.95:   {map50_95:.3f}")

    return {"precision": mp, "recall": mr, "mAP50": map50, "mAP50_95": map50_95}


def run_video_iou_analysis(n_frames: int = 200):
    """Misura la stabilità del tracking confrontando le bbox tra frame consecutivi.

    Per ogni coppia di frame (t, t+1), per ogni bbox al frame t+1 cerco la bbox
    più simile al frame t usando IoU. Un IoU alto (≈1.0) indica che lo stesso
    veicolo è stato rilevato con una bbox quasi identica nei due frame → tracking stabile.

    Nota: questa non è una vera misura di mAP (non c'è ground truth), ma è un
    indicatore affidabile della coerenza temporale del detector + tracker.
    """
    print(f"\n── Analisi IoU su {n_frames} frame del video ──")
    detector    = VehicleDetector(confidence=YOLO_CONFIDENCE)
    cap         = cv2.VideoCapture(VIDEO_PATH)

    iou_scores   = []  # tutti i valori IoU raccolti
    prev_boxes   = []  # bbox del frame precedente
    frame_counts = []  # n. veicoli rilevati per frame
    frame_num    = 0

    while cap.isOpened() and frame_num < n_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame      = resize_frame(frame, FRAME_WIDTH)
        detections = detector.detect(frame)
        curr_boxes = [d.bbox for d in detections]
        frame_counts.append(len(curr_boxes))

        # Confronto le bbox correnti con quelle del frame precedente
        if prev_boxes and curr_boxes:
            for cb in curr_boxes:
                # Per ogni bbox corrente trovo quella precedente con IoU massimo
                best_iou = max((compute_iou(cb, pb) for pb in prev_boxes), default=0.0)
                if best_iou > 0:
                    iou_scores.append(best_iou)  # salvo solo i match effettivi

        prev_boxes = curr_boxes
        frame_num += 1

    cap.release()

    mean_iou      = float(np.mean(iou_scores))   if iou_scores   else 0.0
    mean_vehicles = float(np.mean(frame_counts)) if frame_counts else 0.0

    print(f"  Frame analizzati:            {frame_num}")
    print(f"  Veicoli medi per frame:      {mean_vehicles:.1f}")
    print(f"  IoU medio (frame adiacenti): {mean_iou:.3f}")
    print(f"  Campioni IoU raccolti:       {len(iou_scores)}")

    return iou_scores, frame_counts, mean_iou, mean_vehicles


def plot_results(iou_scores, frame_counts, coco_metrics):
    """Genera e salva i tre grafici di valutazione in un'unica immagine."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # ── Grafico 1: distribuzione degli score IoU ─────────────────────────────
    axes[0].hist(iou_scores, bins=20, color="#e6007e", edgecolor="white", alpha=0.85)
    axes[0].axvline(
        np.mean(iou_scores), color="#1a1a4e", linestyle="--",
        linewidth=2, label=f"Media: {np.mean(iou_scores):.2f}"
    )
    axes[0].set_title("Distribuzione IoU (frame adiacenti)", fontweight="bold")
    axes[0].set_xlabel("IoU")
    axes[0].set_ylabel("Frequenza")
    axes[0].legend()

    # ── Grafico 2: andamento n. veicoli rilevati per frame ───────────────────
    axes[1].plot(frame_counts, color="#1a1a4e", linewidth=1, alpha=0.7)
    axes[1].axhline(
        np.mean(frame_counts), color="#e6007e", linestyle="--",
        linewidth=2, label=f"Media: {np.mean(frame_counts):.1f}"
    )
    axes[1].set_title("Veicoli rilevati per frame", fontweight="bold")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("N. veicoli")
    axes[1].legend()

    # ── Grafico 3: barre con le metriche COCO ────────────────────────────────
    labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    values = [
        coco_metrics["precision"], coco_metrics["recall"],
        coco_metrics["mAP50"],     coco_metrics["mAP50_95"],
    ]
    colors = ["#1a1a4e", "#7c3aed", "#e6007e", "#2a9d8f"]
    bars = axes[2].bar(labels, values, color=colors, edgecolor="white")

    # Mostro il valore numerico sopra ogni barra
    for bar, val in zip(bars, values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9,
        )
    axes[2].set_title("YOLOv8n su COCO128", fontweight="bold")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig("data/detection_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Grafico salvato: data/detection_evaluation.png")


if __name__ == "__main__":
    # Eseguo le due analisi e genero i grafici
    coco_metrics = run_coco_validation()
    iou_scores, frame_counts, mean_iou, mean_vehicles = run_video_iou_analysis(n_frames=200)
    plot_results(iou_scores, frame_counts, coco_metrics)

    print("\n── Riepilogo finale ──")
    print(f"  YOLOv8n mAP@0.5 (COCO128):  {coco_metrics['mAP50']:.3f}")
    print(f"  IoU medio su video reale:    {mean_iou:.3f}")
    print(f"  Veicoli medi/frame:          {mean_vehicles:.1f}")
