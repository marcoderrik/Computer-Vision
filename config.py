import numpy as np

# ── Percorsi video ──────────────────────────────────────────────────────────
# traffic2.mp4 è un video di un incrocio di New York, telecamera fissa
# Il video di output conterrà i bounding box, le zone e il semaforo sovrapposti
VIDEO_PATH  = "data/videos/traffic2.mp4"
OUTPUT_PATH = "data/videos/output2.mp4"

# ── Dimensioni frame ────────────────────────────────────────────────────────
# 640 è la dimensione di input ottimale per YOLOv8 (ci è stato detto a lezione).
# Ridimensionare sempre a questa larghezza mantiene coerenti tutte le soglie in pixel
# indipendentemente dalla risoluzione originale del video.
FRAME_WIDTH = 640

# ── Limite frame ────────────────────────────────────────────────────────────
# 1800 frame a 30fps = circa 60 secondi. Serve per non aspettare troppo in fase
# di sviluppo e test; basta aumentare il numero per elaborare video più lunghi.
MAX_FRAMES = 1800

# ── Zone dell'incrocio ──────────────────────────────────────────────────────
# Le zone sono poligoni definiti manualmente guardando il primo frame del video.
# Ogni poligono identifica una corsia di approccio all'incrocio.
#
# Coordinate in pixel su frame ridimensionato a 640×360:
#   - Asse X: 0 = bordo sinistro, 640 = bordo destro
#   - Asse Y: 0 = bordo superiore, 360 = bordo inferiore
#
# L'incrocio vero e proprio è attorno a y≈210. Le zone coprono le corsie
# PRIMA dell'incrocio, dove i veicoli si fermano ad aspettare il verde.
ZONES = {
    "nord":  np.array([[310, 100], [500, 100], [500, 205], [310, 205]]),  # strada che arriva dall'alto
    "sud":   np.array([[220, 215], [430, 215], [430, 360], [220, 360]]),  # strada che arriva dal basso
    "est":   np.array([[500, 170], [640, 170], [640, 260], [500, 260]]),  # strada laterale destra
    "ovest": np.array([[0,   170], [200, 170], [200, 260], [0,   260]]),  # strada laterale sinistra
}

# ── Posizioni cerchi semaforo sul frame ─────────────────────────────────────
# Coordinate (x, y) del centro dei cerchi disegnati sopra al video.
# Posizionati agli angoli del frame in modo da non coprire le zone di rilevamento.
LIGHT_POSITIONS = {
    "nord":  (560, 30),
    "sud":   (560, 330),
    "est":   (610, 180),
    "ovest": (30,  180),
}

# ── Parametri semaforo ──────────────────────────────────────────────────────
# 90 frame a 30fps = 3 secondi. Il verde rimane attivo almeno 3 secondi prima
# di poter passare a un'altra corsia, anche se quest'ultima diventa più trafficata.
# Senza questo minimo il semaforo cambierebbe ogni frame, il che non ha senso.
MIN_GREEN_FRAMES = 90

# ── Parametri YOLOv8 ────────────────────────────────────────────────────────
# Soglia di confidenza per accettare una detection come valida.
# 0.35 è leggermente più bassa del default (0.4) per catturare più veicoli
# in situazioni di traffico denso o parziale occlusione.
YOLO_CONFIDENCE = 0.35

# ── Parametri analisi movimento ─────────────────────────────────────────────
# Un veicolo è considerato "fermo in coda" se il suo centro non si sposta
# di più di STOPPED_THRESHOLD pixel nelle ultime HISTORY_LEN frame.
#
# HISTORY_LEN=10 a 30fps ≈ 0.33 secondi di osservazione — abbastanza per
# distinguere un veicolo fermo da uno che si muove lentamente.
#
# STOPPED_THRESHOLD=8 pixel: un veicolo a 5 km/h percorre circa 4 px/frame
# a 30fps; 8 pixel di margine copre anche il piccolo "jitter" nella
# bounding box che YOLO genera anche per veicoli perfettamente fermi.
MOTION_HISTORY_LEN      = 10
MOTION_STOPPED_THRESHOLD = 8
