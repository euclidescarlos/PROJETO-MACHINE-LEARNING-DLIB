import os
import cv2
import dlib
import numpy as np
import pickle

# Caminho principal com as pastas de pessoas
base_dir = r"C:\Users\eucli\Desktop\FACULDADE\PROJETO MACHINE LEARNING DLIB\train_photos"

# Detector e extrator de características do Dlib
detector = dlib.get_frontal_face_detector()
shape_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

embeddings_dict = {}

# Percorre as pastas de cada pessoa
for pessoa in os.listdir(base_dir):
    pessoa_dir = os.path.join(base_dir, pessoa)
    if not os.path.isdir(pessoa_dir):
        continue

    embeddings = []
    for arquivo in os.listdir(pessoa_dir):
        caminho_img = os.path.join(pessoa_dir, arquivo)
        img = cv2.imread(caminho_img)
        if img is None:
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        dets = detector(rgb, 1)

        if len(dets) == 0:
            print(f"Nenhuma face detectada em {caminho_img}")
            continue

        for det in dets:
            shape = shape_predictor(rgb, det)
            face_descriptor = face_rec_model.compute_face_descriptor(rgb, shape)
            embeddings.append(np.array(face_descriptor))

    if len(embeddings) > 0:
        embeddings_dict[pessoa] = np.mean(embeddings, axis=0)
        print(f"{pessoa} adicionado(a) com {len(embeddings)} fotos")

print("\nSalvando embeddings...")

# Caminho do arquivo final
saida = os.path.join(os.path.dirname(__file__), "embeddings.pickle")

with open(saida, "wb") as f:
    pickle.dump(embeddings_dict, f)

print(f"Dicionário de embeddings salvo com sucesso em:\n{saida}")
