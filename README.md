# Smart Traffic Monitor

Sistema di monitoraggio del traffico intelligente basato su Computer Vision.
Rileva e traccia i veicoli in un video di un incrocio stradale, stima la coda
reale (veicoli fermi, non in transito) e simula un semaforo adattivo che assegna
il verde alla corsia con piu' veicoli in attesa.

**Progetto d'esame — Introduction to Computer Vision**
Epicode Institute of Technology · A.A. 2025/2026

---

## Deliverable per la valutazione

| Artefatto | Percorso |
|---|---|
| **Video di test** (output pre-generato con annotazioni) | `data/videos/output2.mp4` |
| **Report tecnico PDF** | `report/technical_analysis.pdf` |
| Grafico code nel tempo | `data/queue_history.png` |
| Matrice di confusione HOG+SVM | `data/confusion_matrix.png` |
| Grafici valutazione YOLOv8 | `data/detection_evaluation.png` |

---

## Cosa fa

1. **Legge un video** di un incrocio stradale (telecamera fissa, non drone)
2. **Rileva i veicoli** frame per frame con YOLOv8n (auto, moto, bus, camion)
3. **Traccia ogni veicolo** con un ID univoco attraverso i frame (ByteTrack)
4. **Analizza il moto** di ogni veicolo: fermo in coda vs in transito
5. **Conta i veicoli fermi** in ogni corsia (zone poligonali definite manualmente)
6. **Decide quale semaforo** diventa verde in base alla corsia piu' affollata
7. **Genera una heatmap** con decay esponenziale delle zone piu' trafficate
8. **Salva un video annotato** con bounding box (rosso=fermo, arancio=in moto),
   zone, semafori e heatmap
9. **Produce un grafico** dell'andamento delle code (veicoli fermi) nel tempo

---


### Nota sulla complessita'

Tutti i componenti usano librerie standard del corso (`opencv-python`, `scikit-learn`,
`ultralytics`). I concetti piu' avanzati (ByteTrack, YOLOv8) sono esplicitamente
trattati nel Modulo 4. Non viene usato nulla al di fuori del programma.

---

## Struttura del progetto

```
smart-traffic-monitor/
├── main.py                  # punto di ingresso — esegui questo
├── app.py                   # demo web Gradio (opzionale)
├── config.py                # tutti i parametri configurabili
├── src/
│   ├── preprocessing.py     # resize, normalizzazione, MOG2 background subtraction
│   ├── detector.py          # YOLOv8n — rilevamento veicoli
│   ├── tracker.py           # ByteTrack — tracking multi-oggetto
│   ├── motion.py            # analisi moto: fermo vs in movimento
│   ├── zone_manager.py      # zone poligonali per le corsie
│   ├── counter.py           # conteggio veicoli fermi per zona
│   ├── traffic_light.py     # logica semaforo adattivo
│   ├── heatmap.py           # mappa di densita' con decay esponenziale
│   ├── evaluation.py        # IoU, confusion matrix, grafici
│   ├── evaluate_detection.py# valutazione quantitativa YOLOv8 (Precision, Recall, mAP)
│   ├── classical_detector.py# classificatore HOG + SVM (baseline)
│   └── train_classical.py   # script training HOG+SVM
├── tests/                   # 23 test automatici (pytest)
│   ├── test_preprocessing.py
│   ├── test_detector.py
│   ├── test_tracker.py
│   ├── test_motion.py       # test per l'analisi fermo/in-moto
│   ├── test_zone_manager.py
│   ├── test_counter.py
│   ├── test_heatmap.py
│   ├── test_traffic_light.py
│   └── test_classical_detector.py
├── data/
│   ├── videos/
│   │   ├── traffic2.mp4         # video di input (incrocio NYC, telecamera fissa)
│   │   └── output2.mp4          # VIDEO DI TEST — output pre-generato con annotazioni
│   ├── detection_evaluation.png # grafici valutazione YOLOv8 (Precision, Recall, mAP)
│   ├── confusion_matrix.png     # matrice di confusione HOG+SVM
│   ├── queue_history.png        # andamento code (veicoli fermi) nel tempo
│   ├── vehicles/                # dataset HOG+SVM — classe positiva
│   └── non-vehicles/            # dataset HOG+SVM — classe negativa
├── models/
│   └── svm_classifier.pkl   # modello HOG+SVM gia' addestrato
├── report/
│   ├── technical_analysis.html  # report tecnico completo (web)
│   └── technical_analysis.pdf   # REPORT TECNICO — versione PDF gia' generata
└── requirements.txt
```

---

## Setup

### 1. Installa le dipendenze

```bash
pip install -r requirements.txt
```

### 2. Scarica il video di test e il dataset

Il video di input e il dataset HOG+SVM sono ospitati su Hugging Face
(troppo grandi per GitHub). Scaricali con:

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='marcoderrik/smart-traffic-monitor-assets',
    repo_type='dataset',
    local_dir='data',
)
"
```

Questo scarica automaticamente:
- `data/videos/traffic2.mp4` — video di input (incrocio NYC)
- `data/vehicles/` — dataset HOG+SVM classe positiva
- `data/non-vehicles/` — dataset HOG+SVM classe negativa

### 3. (Opzionale) Ricalibra le zone per il tuo video

Le zone in `config.py` sono calibrate per il video NYC a 640×360.
Per verificarle sul tuo video:

```python
import cv2, numpy as np
from config import ZONES, FRAME_WIDTH
from src.preprocessing import resize_frame

cap = cv2.VideoCapture("data/videos/traffic2.mp4")
ret, frame = cap.read()
frame = resize_frame(frame, FRAME_WIDTH)
cap.release()

for name, poly in ZONES.items():
    cv2.polylines(frame, [poly], True, (0, 255, 0), 2)
    cx, cy = int(poly[:,0].mean()), int(poly[:,1].mean())
    cv2.putText(frame, name, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

cv2.imwrite("data/zone_check.jpg", frame)
```

---

## Utilizzo

### Avviare il sistema principale

```bash
python main.py
```

Si apre una finestra con il video annotato in tempo reale.
Premi **Q** per fermare.

Output salvati al termine:
- `data/videos/output2.mp4` — video annotato
- `data/queue_history.png` — grafico coda (veicoli fermi) per corsia nel tempo

### Legenda del video annotato

| Elemento | Significato |
|---|---|
| Rettangolo **rosso** | Veicolo fermo in coda |
| Rettangolo **arancione** | Veicolo in movimento / transito |
| Zone **colorate** | Corsie monitorate (nord/sud/est/ovest) |
| Cerchio **verde** | Semaforo verde (corsia con piu' veicoli in coda) |
| Cerchi **rossi** | Semaforo rosso |
| **Heatmap** JET | Densita' di traffico (blu=bassa, rosso=alta) |
| Contatori in alto a sinistra | N. veicoli fermi per zona nel frame corrente |

### Demo web (Gradio)

```bash
python app.py
# poi apri http://localhost:7860
```

### Addestrare il classificatore HOG+SVM

Scarica il dataset da Kaggle ("Vehicle Detection Image Set" di Udacity),
estrai le cartelle `vehicles/` e `non-vehicles/` in `data/`, poi:

```bash
python -m src.train_classical
```

Stampa accuracy/F1 e salva il modello in `models/svm_classifier.pkl`.
Risultato atteso: ~96% accuracy su 3552 immagini di test.

### Eseguire i test

```bash
pytest tests/ -v
```

23 test, tutti passing. Coprono: preprocessing, detector, tracker, motion
analyzer, zone manager, counter (con e senza filtro moto), heatmap, traffic
light, classificatore classico.

### Report tecnico PDF

Il report e' gia' disponibile in `report/technical_analysis.pdf`.
In alternativa, apri `report/technical_analysis.html` nel browser e usa Ctrl+P → Salva come PDF.

---

## Parametri configurabili (`config.py`)

| Parametro | Default | Descrizione |
|---|---|---|
| `VIDEO_PATH` | `data/videos/traffic2.mp4` | Video di input |
| `OUTPUT_PATH` | `data/videos/output2.mp4` | Video annotato di output |
| `FRAME_WIDTH` | `640` | Larghezza frame (px) — nativa YOLOv8 |
| `MAX_FRAMES` | `1800` | Frame massimi (~60s a 30fps) |
| `ZONES` | 4 zone NYC | Poligoni delle corsie in pixel su frame 640px |
| `LIGHT_POSITIONS` | 4 posizioni | Coordinate dei cerchi semaforo sul frame |
| `MIN_GREEN_FRAMES` | `90` | Durata minima verde (~3s a 30fps) |
| `YOLO_CONFIDENCE` | `0.35` | Soglia confidenza detection YOLOv8 |
| `MOTION_HISTORY_LEN` | `10` | Frame da osservare per classificare fermo/moto |
| `MOTION_STOPPED_THRESHOLD` | `8` | Spostamento massimo (px) per classificare "fermo" |

---

## Tecnologie usate

| Libreria | Uso | Modulo corso |
|---|---|---|
| `opencv-python` | I/O video, resize, GaussianBlur, drawing, MOG2 | 1, 4 |
| `numpy` | Operazioni matriciali su frame e feature vector | 1 |
| `ultralytics` | YOLOv8n per rilevamento veicoli | 4 |
| `supervision` | ByteTrack per tracking multi-oggetto | 4 |
| `scikit-learn` | LinearSVC, StandardScaler, confusion matrix, F1 | 3 |
| `scikit-image` | Estrazione feature HOG | 2 |
| `matplotlib` / `seaborn` | Grafici, confusion matrix, queue history | 3 |
| `pytest` | Test automatici | — |
| `gradio` | Demo web interattiva | — |

---

## Risultati

| Componente | Metrica | Valore |
|---|---|---|
| HOG + SVM | Accuracy (test set 3552 img) | **96%** |
| HOG + SVM | F1-score (media pesata) | **0.96** |
| YOLOv8n | mAP@0.5 (COCO128 ufficiale) | **0.605** |
| YOLOv8n | mAP@0.5:0.95 (COCO128) | **0.446** |
| ByteTrack | IoU medio (frame adiacenti) | **0.955** |

---

## Limiti noti (da dichiarare all'esame)

- **Zone manuali**: i poligoni delle corsie sono definiti a mano su un singolo video.
  Per video diversi vanno ricalibrati. Un approccio robusto userebbe lane detection
  automatica (filtro di Hough o rete di segmentazione).
- **mAP su COCO, non sull'incrocio specifico**: YOLOv8 non e' stato fine-tuned
  su dati annotati di questo incrocio. Le metriche mAP sono quelle ufficiali del
  modello pre-trained, non misurate sul video specifico.
- **IoU medio = stabilita' tracker, non mAP**: l'IoU calcolato su frame consecutivi
  misura la coerenza temporale del tracker, non la qualita' rispetto a ground truth.
- **Velocita'**: ~1-2 fps su CPU. Su GPU (anche entry-level) si raggiungono 30+ fps.
- **Solo luce diurna**: non testato su video notturni. Per uso notturno aggiungere
  CLAHE nel preprocessing.
- **Prima dell'incrocio, non sull'incrocio**: il sistema monitora le corsie
  di approccio. I veicoli che attraversano l'incrocio vengono ignorati una volta
  usciti dalle zone.

---

## Note tecniche per il deployment

- YOLOv8 su CPU e' lento. Su Google Colab con GPU gratuita gira a 30+ fps.
- Le zone in `config.py` vanno ricalibrate per ogni nuovo video.
- Il video deve essere da telecamera fissa (non drone dall'alto).
