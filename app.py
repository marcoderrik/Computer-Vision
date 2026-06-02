"""
Interfaccia web del Smart Traffic Monitor costruita con Gradio.
Permette di caricare un video dal browser, scegliere quanti frame elaborare
e scaricare il video annotato risultante.

Utilizzo:
    python app.py
    poi apri il browser su http://localhost:7860
"""
import tempfile
import os
import cv2
import gradio as gr

from config import (
    ZONES, LIGHT_POSITIONS, MIN_GREEN_FRAMES, YOLO_CONFIDENCE, FRAME_WIDTH,
    MOTION_HISTORY_LEN, MOTION_STOPPED_THRESHOLD,
)
from src.preprocessing import resize_frame
from src.detector import VehicleDetector
from src.tracker import VehicleTracker
from src.zone_manager import Zone, ZoneManager
from src.counter import LaneCounter
from src.motion import MotionAnalyzer
from src.traffic_light import TrafficLightController
from src.heatmap import HeatmapAccumulator

# ── Componenti condivisi tra le richieste ────────────────────────────────────
# Il detector e le zone vengono creati una volta sola all'avvio del server.
# Ricaricarli ad ogni richiesta richiederebbe 2+ secondi su CPU.
# Il tracker e gli altri componenti con stato invece vengono ricreati per ogni
# chiamata, perché ogni elaborazione deve partire da zero.
_detector = VehicleDetector(confidence=YOLO_CONFIDENCE)
_zones    = [Zone(name=n, polygon=p) for n, p in ZONES.items()]


def process_video(video_path: str, max_frames: int = 300, show_heatmap: bool = True) -> str:
    """Elabora il video caricato e restituisce il path del video annotato.

    Gradio chiama questa funzione quando l'utente clicca "Analizza video".
    Il file di output viene scritto in una directory temporanea gestita dal sistema;
    Gradio si occupa di mostrarlo all'utente e di fare il cleanup.
    """
    if video_path is None:
        return None  # nessun video caricato, non faccio nulla

    # ── Inizializzazione componenti con stato (uno per richiesta) ────────────
    # Questi oggetti mantengono memoria tra i frame, quindi non possono essere
    # condivisi tra più richieste parallele — ne creo uno nuovo per ogni chiamata.
    tracker        = VehicleTracker()
    motion_analyzer = MotionAnalyzer(
        history_len=MOTION_HISTORY_LEN,
        stopped_threshold=MOTION_STOPPED_THRESHOLD,
    )
    zone_manager = ZoneManager(_zones)
    counter      = LaneCounter(zone_names=list(ZONES.keys()))
    light_ctrl   = TrafficLightController(
        zone_names=list(ZONES.keys()), min_green_frames=MIN_GREEN_FRAMES
    )

    # ── Apertura video e calcolo dimensioni ──────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # fallback 30fps se il metadato manca

    ret, sample = cap.read()
    if not ret:
        cap.release()
        return None  # video vuoto o corrotto

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # torno all'inizio
    sample_r = resize_frame(sample, width=FRAME_WIDTH)
    h, w     = sample_r.shape[:2]

    heatmap_acc = HeatmapAccumulator(frame_shape=(h, w))

    # ── File di output temporaneo ────────────────────────────────────────────
    # Uso un file temporaneo perché Gradio ha bisogno di un path su disco.
    # delete=False perché Gradio lo legge dopo la chiusura del file.
    tmp      = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp.name
    tmp.close()
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # ── Loop di elaborazione ─────────────────────────────────────────────────
    frame_number = 0
    while cap.isOpened() and frame_number < int(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, width=FRAME_WIDTH)

        # Pipeline identica a main.py: detect → track → motion → zone → count → light
        detections      = _detector.detect(frame)
        tracked_vehicles = tracker.update(detections, frame)
        motion_states   = motion_analyzer.update(tracked_vehicles)

        zone_assignments = {}
        for vehicle in tracked_vehicles:
            zone = zone_manager.get_zone(vehicle.bbox)
            if zone:
                zone_assignments[vehicle.track_id] = zone
            heatmap_acc.add_vehicle(vehicle.bbox)

        # Solo i veicoli fermi vengono contati come "in coda"
        counter.update(tracked_vehicles, zone_assignments, motion_states)
        counts      = counter.get_counts()
        light_state = light_ctrl.update(counts, frame_number)

        # ── Annotazioni sul frame ────────────────────────────────────────────
        frame = zone_manager.draw_all(frame)
        if show_heatmap:
            frame = heatmap_acc.overlay(frame, alpha=0.3)  # facoltativo dall'UI
        frame = light_ctrl.draw_lights(frame, light_state, LIGHT_POSITIONS)

        # Bounding box colorati in base allo stato (fermo / in movimento)
        for vehicle in tracked_vehicles:
            x1, y1, x2, y2 = vehicle.bbox
            is_stopped = motion_states.get(vehicle.track_id, False)
            color  = (0, 0, 220) if is_stopped else (0, 165, 255)
            label  = f"ID:{vehicle.track_id} {'[FERMO]' if is_stopped else vehicle.class_name}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Contatori veicoli fermi per zona, in alto a sinistra
        for i, (zone_name, count) in enumerate(counts.items()):
            cv2.putText(
                frame, f"{zone_name}: {count}",
                (10, 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

        out.write(frame)
        heatmap_acc.tick()  # decay esponenziale
        frame_number += 1

    cap.release()
    out.release()
    return out_path  # Gradio mostrerà questo file all'utente


# ── Interfaccia Gradio ───────────────────────────────────────────────────────
# gr.Blocks permette di strutturare l'interfaccia con righe e colonne.
# È più flessibile di gr.Interface che ha un layout fisso input→output.
with gr.Blocks(title="Smart Traffic Monitor") as demo:

    gr.Markdown("""
    # Smart Traffic Monitor
    Carica un video di un incrocio stradale (ripresa fissa, non drone).
    Il sistema rileva i veicoli, li traccia e simula un semaforo intelligente
    che assegna il verde alla corsia con piu' veicoli **fermi in coda**.
    """)

    # Layout a due colonne: controlli a sinistra, video output a destra
    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Video input")

            # Slider per limitare i frame elaborati (ogni 100 frame ≈ 3.3 secondi)
            max_frames = gr.Slider(
                minimum=100, maximum=900, value=300, step=100,
                label="Frame da elaborare (300 = ~10 secondi a 30fps)"
            )

            # Checkbox per attivare/disattivare la heatmap (utile per vedere meglio le bbox)
            show_heatmap = gr.Checkbox(value=True, label="Mostra heatmap densita'")

            btn = gr.Button("Analizza video", variant="primary")

        with gr.Column(scale=1):
            video_output = gr.Video(label="Video annotato")

    # Legenda degli elementi visivi nel video annotato
    gr.Markdown("""
    ### Legenda
    - **Rettangoli rossi** — veicoli fermi in coda
    - **Rettangoli arancioni** — veicoli in movimento/transito
    - **Zone colorate** — corsie monitorate (nord/sud/est/ovest)
    - **Cerchio verde** — corsia con semaforo verde (la piu' trafficata)
    - **Cerchi rossi** — corsie con semaforo rosso
    - **Heatmap blu→rosso** — densita' del traffico recente

    > **Nota:** le zone sono calibrate sul video NYC (`traffic2.mp4`).
    > Per un video diverso modifica `ZONES` in `config.py`.
    """)

    # Collego il bottone alla funzione process_video
    btn.click(
        fn=process_video,
        inputs=[video_input, max_frames, show_heatmap],
        outputs=video_output,
    )


if __name__ == "__main__":
    # share=False: l'interfaccia è accessibile solo in locale (no tunnel pubblico)
    demo.launch(share=False, theme=gr.themes.Base())
