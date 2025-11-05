import os
import cv2
import dlib
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score

# === Caminhos ===
TEST_DIR = r"C:\Users\eucli\Desktop\FACULDADE\PROJETO MACHINE LEARNING DLIB\test_dir"
EMBEDDINGS_PATH = r"C:\Users\eucli\Desktop\FACULDADE\PROJETO MACHINE LEARNING DLIB\embeddings.pickle"
CSV_OUTPUT = "resultados_teste_acuracia.csv"

# === Carrega embeddings treinados ===
with open(EMBEDDINGS_PATH, "rb") as f:
    known_faces = pickle.load(f)

# === Inicializa modelos Dlib ===
detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
facerec = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

# === Parâmetros ===
threshold = 0.35

# === Listas para métricas ===
y_true, y_pred, distances = [], [], []
df_resultados = []

print("Pastas detectadas:", os.listdir(TEST_DIR))

# === Loop principal ===
for person_name in os.listdir(TEST_DIR):
    person_path = os.path.join(TEST_DIR, person_name)
    if not os.path.isdir(person_path):
        continue
    print(f"\nTestando imagens de: {person_name}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Erro ao ler {img_name}")
            continue

        dets = detector(img, 1)
        if len(dets) == 0:
            print(f"Nenhum rosto detectado em {img_name}")
            continue

        # Usa apenas o primeiro rosto detectado
        d = dets[0]
        shape = sp(img, d)
        face_descriptor = np.array(facerec.compute_face_descriptor(img, shape))

        min_dist = float("inf")
        best_match = None

        for known_name, emb in known_faces.items():
            dist = np.linalg.norm(face_descriptor - emb)
            if dist < min_dist:
                min_dist = dist
                best_match = known_name

        pred_name = best_match if min_dist < threshold else "Desconhecido"

        y_true.append(person_name)
        y_pred.append(pred_name)
        distances.append(min_dist)

        df_resultados.append({
            "Imagem": img_name,
            "Pessoa Real": person_name,
            "Pessoa Prevista": pred_name,
            "Distância": round(min_dist, 4)
        })

# === Converte em DataFrame ===
df = pd.DataFrame(df_resultados)

# Corrige exportação para CSV com separador compatível com Excel em PT-BR
df.to_csv(CSV_OUTPUT, sep=";", index=False, encoding="utf-8-sig")

print(f"\n✅ Resultados salvos corretamente em: {CSV_OUTPUT}")


# === Métricas ===
acuracia = accuracy_score(y_true, y_pred)
try:
    y_true_bin = [1 if y == p else 0 for y, p in zip(y_true, y_pred)]
    y_score = [1 - (d / threshold) for d in distances]
    roc_auc = roc_auc_score(y_true_bin, y_score)
except:
    roc_auc = np.nan

print("\n=== RESULTADOS GERAIS ===")
print(f"Acurácia geral: {acuracia * 100:.2f}%")
print(f"ROC AUC: {roc_auc:.3f}")

# Resumo de acertos por pessoa
df["Acertou"] = df["Pessoa Real"] == df["Pessoa Prevista"]
acertos_por_pessoa = df.groupby("Pessoa Real")["Acertou"].mean().reset_index()
acertos_por_pessoa["Acertou"] = (acertos_por_pessoa["Acertou"] * 100).round(2)
print("\nAcurácia individual por pessoa:")
print(acertos_por_pessoa)

print("\nAmostra de resultados:")
print(df.head(10))

# === MATRIZ DE CONFUSÃO ===
cm = confusion_matrix(y_true, y_pred, labels=list(known_faces.keys()) + ["Desconhecido"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(known_faces.keys()) + ["Desconhecido"])
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Matriz de Confusão - Reconhecimento Facial (Dlib)")
plt.tight_layout()
plt.savefig("matriz_confusao.png", dpi=300)
plt.show()

# === HISTOGRAMA DAS DISTÂNCIAS ===
plt.figure(figsize=(8,5))
plt.hist(distances, bins=20, color="skyblue", edgecolor="black")
plt.axvline(threshold, color="red", linestyle="--", label=f"Threshold = {threshold}")
plt.title("Distribuição das Distâncias de Embeddings")
plt.xlabel("Distância Euclidiana")
plt.ylabel("Frequência")
plt.legend()
plt.tight_layout()
plt.savefig("grafico_distancias.png", dpi=300)
plt.show()

print("\n📊 Gráficos salvos como 'matriz_confusao.png' e 'grafico_distancias.png'")
