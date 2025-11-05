import cv2
import dlib
import numpy as np
import time
import pickle
from datetime import datetime
from scipy.spatial import distance
import winsound  

# ---------------- CONFIGURAÇÕES ----------------
LOG_FILE = "registro_entradas_saidas.txt"
ENTRY_SECONDS = 10.0
EXIT_SECONDS = 10.0
ALERT_SECONDS = 60.0
ALERT_INTERVAL = 5.0
CONFIDENCE_THRESHOLD = 0.35  # distância máxima para considerar reconhecimento

# ---------------- INICIALIZAÇÃO ----------------
print("Carregando modelos do Dlib...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

print("Carregando embeddings conhecidos...")
try:
    with open("embeddings.pickle", "rb") as f:
        known_faces = pickle.load(f)
        print(f"{len(known_faces)} pessoas conhecidas carregadas: {list(known_faces.keys())}")
except FileNotFoundError:
    known_faces = {}
    print(" Nenhum arquivo de embeddings encontrado!")

cap = cv2.VideoCapture(0)
people_tracking = {}

if not cap.isOpened():
    print("Erro ao acessar a câmera")
    exit()
else:
    print("Câmera acessada com sucesso. Pressione 'q' para sair.")

# ---------------- FUNÇÕES ----------------

def compute_embedding(rgb_frame, shape):
    """Gera o embedding facial a partir do frame RGB e landmarks detectados."""
    face_descriptor = face_rec_model.compute_face_descriptor(rgb_frame, shape)
    return np.array(face_descriptor)

def recognize_face(rgb_frame):
    """Reconhece uma face dentro do frame RGB."""
    dets = detector(rgb_frame, 1)
    if len(dets) == 0:
        return "Desconhecido", 1.0

    shape = predictor(rgb_frame, dets[0])
    embedding = compute_embedding(rgb_frame, shape)

    min_dist = float("inf")
    label = "Desconhecido"
    for name, known_emb in known_faces.items():
        dist = distance.euclidean(embedding, known_emb)
        if dist < min_dist:
            min_dist = dist
            if dist < CONFIDENCE_THRESHOLD:
                label = name

    return label, min_dist

def log_event(log_file, label, event):
    event_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_file.write(f"{event_time} - {label}: {event}\n")
    log_file.flush()
    print(f"{event_time} - {label}: {event}")

def draw_bar(frame, x, y, w, progress, color):
    cv2.rectangle(frame, (x, y-20), (x + progress, y-10), color, -1)
    cv2.rectangle(frame, (x, y-20), (x + w, y-10), (255, 255, 255), 1)

def draw_face(frame, bbox, label, distance_val, recognized=True):
    x, y, w, h = bbox
    color = (0, 255, 0) if recognized else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    text_y = max(y-35,0)
    cv2.putText(frame, f"{label} ({distance_val:.2f})" if recognized else "Desconhecido",
                (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def handle_entry(person, current_time, bbox, frame, log_file):
    x, y, w, h = bbox
    if person['seen_start'] is None:
        person['seen_start'] = current_time
    seen_time = current_time - person['seen_start']
    bar_width = min(int((seen_time / ENTRY_SECONDS) * w), w)
    draw_bar(frame, x, y, w, bar_width, (0, 255, 0))
    cv2.putText(frame, f"{min(int(seen_time), int(ENTRY_SECONDS))}s/{int(ENTRY_SECONDS)}s",
                (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if seen_time >= ENTRY_SECONDS:
        person['present'] = True
        person['entry_time'] = current_time
        person['seen_start'] = None
        person['absent_since'] = None
        person['leave_start'] = None
        person['last_alert'] = current_time  # inicia o controle de alerta
        log_event(log_file, person['label'], "ENTRADA")

def handle_exit(person, current_time, bbox, frame, log_file):
    x, y, w, h = bbox
    if person['leave_start'] is None:
        person['leave_start'] = current_time
    leave_time = current_time - person['leave_start']
    bar_width = min(int((leave_time / EXIT_SECONDS) * w), w)
    draw_bar(frame, x, y, w, bar_width, (0, 0, 255))
    cv2.putText(frame, f"{min(int(leave_time), int(EXIT_SECONDS))}s/{int(EXIT_SECONDS)}s",
                (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if leave_time >= EXIT_SECONDS:
        total_time = current_time - (person['entry_time'] or current_time)
        log_event(log_file, person['label'], f"SAÍDA (Total: {total_time:.2f}s)")
        for key in ['present','entry_time','seen_start','leave_start','absent_since','last_alert']:
            person[key] = None
        person['present'] = False

def check_alerts(log_file, current_time):
    """Verifica se alguém está presente há mais de 60s e gera alertas a cada 5s."""
    for name, person in people_tracking.items():
        if person.get('present') and person.get('entry_time'):
            time_present = current_time - person['entry_time']
            if time_present >= ALERT_SECONDS:
                if current_time - person.get('last_alert', 0) >= ALERT_INTERVAL:
                    winsound.Beep(1500, 300)
                    log_event(log_file, name, f" EXCEDENDO TEMPO ({int(time_present)}s)")
                    person['last_alert'] = current_time

# ---------------- LOOP PRINCIPAL ----------------
with open(LOG_FILE, 'a') as log_file:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Não foi possível receber o frame. Saindo ...")
            break 

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        dets = detector(rgb_frame, 1)
        current_time = time.time()
        detected_in_frame = set()

        for det in dets:
            x, y, w, h = det.left(), det.top(), det.width(), det.height()
            label, dist = recognize_face(rgb_frame)
            recognized = label != "Desconhecido"
            if recognized:
                detected_in_frame.add(label)

                if label not in people_tracking:
                    people_tracking[label] = {
                        'label': label,
                        'present': False,
                        'entry_time': None,
                        'seen_start': None,
                        'leave_start': None,
                        'absent_since': None,
                        'last_alert': 0,
                        'last_bbox': None
                    }

                person = people_tracking[label]
                person['last_bbox'] = (x, y, w, h)

                if not person['present']:
                    handle_entry(person, current_time, (x, y, w, h), frame, log_file)
                else:
                    total_time = current_time - (person['entry_time'] or current_time)
                    cv2.putText(frame, f"{label} (presente) - {int(total_time)}s no local",
                                (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    if person['absent_since'] is not None:
                        handle_exit(person, current_time, (x, y, w, h), frame, log_file)

            draw_face(frame, (x, y, w, h), label, dist, recognized)

        # Pós-processamento para ausentes
        for name, pdata in list(people_tracking.items()):
            if name not in detected_in_frame:
                if pdata['present']:
                    if pdata['absent_since'] is None:
                        pdata['absent_since'] = current_time
                    pdata['leave_start'] = None
                else:
                    pdata['seen_start'] = None
                    pdata['last_bbox'] = None

        # 🔔 Verifica alertas mesmo sem enquadramento
        check_alerts(log_file, current_time)

        cv2.imshow('Reconhecimento Facial (dlib)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
