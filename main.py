"""
Pipeline principale del sistema Smart Traffic Monitor.
Legge il video, esegue detection + tracking + analisi del movimento,
disegna le annotazioni e salva il video di output.

Utilizzo: python main.py
"""
import cv2
from config import (
    VIDEO_PATH, OUTPUT_PATH, FRAME_WIDTH, MAX_FRAMES,
    ZONES, LIGHT_POSITIONS, MIN_GREEN_FRAMES, YOLO_CONFIDENCE,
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
from src.evaluation import plot_queue_over_time


def main():
    # ── Inizializzazione dei componenti ─────────────────────────────────────
    print("Inizializzazione modelli...")

    # Il detector carica YOLOv8n (si scarica automaticamente se non presente)
    detector = VehicleDetector(confidence=YOLO_CONFIDENCE)

    # Il tracker mantiene gli ID dei veicoli tra un frame e l'altro
    tracker = VehicleTracker()

    # L'analizzatore del moto tiene traccia delle ultime posizioni di ogni veicolo
    motion_analyzer = MotionAnalyzer(
        history_len=MOTION_HISTORY_LEN,
        stopped_threshold=MOTION_STOPPED_THRESHOLD,
    )

    # Costruisco gli oggetti Zone a partire dal dizionario in config.py
    zones = [Zone(name=n, polygon=p) for n, p in ZONES.items()]
    zone_manager = ZoneManager(zones)

    # Il counter conta i veicoli fermi in ogni zona, il controller gestisce i semafori
    counter   = LaneCounter(zone_names=list(ZONES.keys()))
    light_ctrl = TrafficLightController(
        zone_names=list(ZONES.keys()), min_green_frames=MIN_GREEN_FRAMES
    )

    # ── Apertura del video di input ──────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Errore: impossibile aprire il video {VIDEO_PATH}")
        return

    # Leggo le proprietà del video: fps e dimensioni del frame ridimensionato
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # fallback a 30 se il metadato non è disponibile
    ret, sample = cap.read()
    if not ret:
        print("Errore: impossibile leggere il primo frame")
        return

    # Torno all'inizio del video dopo aver letto il frame di esempio
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    sample_resized = resize_frame(sample, width=FRAME_WIDTH)
    h, w = sample_resized.shape[:2]  # altezza e larghezza dopo il resize

    # ── Inizializzazione heatmap e writer del video di output ────────────────
    heatmap_acc = HeatmapAccumulator(frame_shape=(h, w))

    # mp4v è il codec H.264 supportato da OpenCV su tutte le piattaforme
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Dizionario per salvare la storia delle code nel tempo (usato per il grafico finale)
    queue_history = {name: [] for name in ZONES.keys()}
    frame_number  = 0

    # ── Loop principale frame per frame ─────────────────────────────────────
    print("Elaborazione video... premi Q per fermare")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # video finito

        # 1. Preprocessing: ridimensiono a 640px di larghezza
        frame = resize_frame(frame, width=FRAME_WIDTH)

        # 2. Detection: YOLOv8 rileva i veicoli nel frame corrente
        detections = detector.detect(frame)

        # 3. Tracking: ByteTrack associa le detection agli ID dei frame precedenti
        tracked_vehicles = tracker.update(detections, frame)

        # 4. Analisi moto: per ogni veicolo calcolo se è fermo o in movimento
        #    Restituisce un dizionario {track_id: True/False}
        motion_states = motion_analyzer.update(tracked_vehicles)

        # 5. Assegnazione zone: verifico in quale corsia si trova il centroide
        #    di ogni veicolo e accumulo le posizioni nella heatmap
        zone_assignments = {}
        for vehicle in tracked_vehicles:
            zone = zone_manager.get_zone(vehicle.bbox)
            if zone:
                zone_assignments[vehicle.track_id] = zone  # il veicolo è in una corsia
            heatmap_acc.add_vehicle(vehicle.bbox)           # aggiorno la heatmap per tutti

        # 6. Conteggio: conto solo i veicoli fermi (in_coda) in ogni zona
        counter.update(tracked_vehicles, zone_assignments, motion_states)
        counts = counter.get_counts()  # es. {"nord": 2, "sud": 5, "est": 0, "ovest": 1}

        # 7. Semaforo: aggiorno lo stato semaforico in base ai conteggi
        light_state = light_ctrl.update(counts, frame_number)

        # Salvo i conteggi per il grafico storico da generare alla fine
        for name, count in counts.items():
            queue_history[name].append(count)

        # ── Disegno le annotazioni sul frame ────────────────────────────────
        frame = zone_manager.draw_all(frame)           # zone colorate semitrasparenti
        frame = heatmap_acc.overlay(frame, alpha=0.3)  # heatmap con trasparenza 30%
        frame = light_ctrl.draw_lights(frame, light_state, LIGHT_POSITIONS)  # cerchi semaforo

        # Bounding box per ogni veicolo tracciato
        for vehicle in tracked_vehicles:
            x1, y1, x2, y2 = vehicle.bbox
            is_stopped = motion_states.get(vehicle.track_id, False)

            # rosso (BGR: 0,0,220) = fermo in coda; arancione (0,165,255) = in movimento
            color = (0, 0, 220) if is_stopped else (0, 165, 255)
            label = f"ID:{vehicle.track_id} {'[FERMO]' if is_stopped else vehicle.class_name}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Contatori in alto a sinistra: veicoli fermi per zona nel frame corrente
        for i, (zone_name, count) in enumerate(counts.items()):
            cv2.putText(
                frame, f"{zone_name}: {count}",
                (10, 20 + i * 20),   # ogni riga è 20px più in basso della precedente
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

        # ── Salvo il frame annotato e faccio avanzare la heatmap ────────────
        out.write(frame)
        heatmap_acc.tick()  # applica il decay esponenziale alla heatmap
        frame_number += 1

        # Limite frame: evita di processare video troppo lunghi
        if frame_number >= MAX_FRAMES:
            print(f"Raggiunto limite di {MAX_FRAMES} frame, stop.")
            break

        # Mostra il video in tempo reale; Q interrompe
        cv2.imshow("Smart Traffic Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Cleanup e output finale ──────────────────────────────────────────────
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\nVideo salvato in: {OUTPUT_PATH}")
    print(f"Frame elaborati: {frame_number}")

    # Genera il grafico dell'andamento delle code nel tempo e lo salva come PNG
    plot_queue_over_time(queue_history, save_path="data/queue_history.png")


if __name__ == "__main__":
    main()
