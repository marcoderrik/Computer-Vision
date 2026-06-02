"""
Script di training del classificatore HOG + SVM.

Carica il dataset Udacity Vehicle Detection Image Set (da inserire in data/),
divide in training/test set, addestra il modello e stampa le metriche.
Il modello addestrato viene salvato in models/svm_classifier.pkl.

Utilizzo:
    python -m src.train_classical

Dataset atteso:
    data/vehicles/      (immagini di veicoli, label=1)
    data/non-vehicles/  (immagini di strade/edifici, label=0)
"""
import sys
import os

# Aggiunge la root del progetto al path per poter importare i moduli src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.classical_detector import ClassicalDetector


def load_images_from_folder(folder: str, label: int):
    """Carica tutte le immagini da una cartella e le etichetta con `label`.

    Restituisce due liste parallele: immagini e label corrispondenti.
    Usa sorted() per garantire un ordine deterministico tra sistemi operativi diversi.
    """
    images, labels = [], []
    for fname in sorted(os.listdir(folder)):
        # Accetto solo formati immagine comuni
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(folder, fname))
        if img is not None:  # salto i file corrotti o non leggibili
            images.append(img)
            labels.append(label)
    return images, labels


if __name__ == "__main__":
    # ── Caricamento dataset ──────────────────────────────────────────────────
    print("Caricamento dataset...")
    v_imgs,  v_labels  = load_images_from_folder("data/vehicles",     label=1)
    nv_imgs, nv_labels = load_images_from_folder("data/non-vehicles", label=0)

    images = v_imgs  + nv_imgs
    labels = v_labels + nv_labels

    print(f"Totale immagini: {len(images)} "
          f"(veicoli: {len(v_imgs)}, non-veicoli: {len(nv_imgs)})")

    # ── Split train/test ─────────────────────────────────────────────────────
    # test_size=0.2 → 80% training, 20% test
    # stratify=labels → mantiene le proporzioni delle classi in entrambi i set
    # random_state=42 → risultati riproducibili
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Training su {len(X_train)} campioni, test su {len(X_test)}...")

    # ── Addestramento ────────────────────────────────────────────────────────
    # Il fit estrae le feature HOG da tutte le immagini e addestra lo StandardScaler+SVM
    detector = ClassicalDetector()
    detector.fit(X_train, y_train)

    # ── Valutazione sul test set ─────────────────────────────────────────────
    print("\n--- Risultati HOG+SVM ---")
    preds = [detector.predict(img) for img in X_test]
    # classification_report mostra precision, recall, F1 e support per ogni classe
    print(classification_report(y_test, preds, target_names=["non-vehicle", "vehicle"]))

    # ── Salvataggio modello ──────────────────────────────────────────────────
    # Il file .pkl contiene l'intera pipeline (scaler + svm) serializzata con pickle
    detector.save("models/svm_classifier.pkl")
    print("Modello salvato in models/svm_classifier.pkl")
