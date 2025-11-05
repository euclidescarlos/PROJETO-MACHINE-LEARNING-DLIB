# 🧠 Sistema de Reconhecimento Facial com **Dlib**: ArticEye

Este projeto implementa um sistema completo de **reconhecimento facial** utilizando a biblioteca **Dlib**.
O sistema é dividido em **três módulos principais**, cada um com uma função específica no pipeline de criação, teste e execução do reconhecimento.

---

## 📁 Estrutura do Projeto

```
📂 projeto_reconhecimento_facial/
├── create_embedding.py      # Geração do dataset e extração dos embeddings faciais
├── reconhecimento.py        # Sistema principal de reconhecimento e alertas
├── teste_acuracia.py        # Testes de acurácia e análise de desempenho
├── train_photos/            # Imagens de treino
└── test_dir/                # Imagens de teste
```

---

## 🧩 1. **create_embedding.py**

### 🔍 Função:

Criação do **dataset facial** a partir das imagens disponíveis na pasta `train_photos`.
O código detecta os rostos e extrai **vetores de características faciais (embeddings)** com o modelo `dlib_face_recognition_resnet_model_v1`.

Esses **embeddings (vetores de 128 dimensões)** descrevem matematicamente os rostos, permitindo comparações precisas.

### 📦 Bibliotecas Utilizadas:

```python
import os          # Interação com sistema de arquivos (criar, mover, excluir pastas e arquivos)
import cv2         # Processamento de imagens (OpenCV)
import dlib        # Detecção facial e extração de landmarks (pontos do rosto)
import numpy as np # Operações matemáticas e vetoriais
import pickle      # Armazenamento e leitura de dados complexos (embeddings)
```

### ⚙️ Funcionamento:

* Percorre as imagens de cada pessoa;
* Detecta rostos com `dlib.get_frontal_face_detector()`;
* Extrai embeddings de 128 dimensões;
* Salva os dados em um arquivo `.pkl` com o nome da pessoa e os vetores correspondentes.

---

## 🚨 2. **reconhecimento.py**

### 🔍 Função:

Realiza o **reconhecimento facial em tempo real**, registrando **entradas e saídas** e emitindo **alertas sonoros** conforme a **NR-36**.

### 📦 Bibliotecas Utilizadas:

```python
import cv2
import dlib
import numpy as np
import time
import pickle
from datetime import datetime
from scipy.spatial import distance
import winsound
```

### 💡 Detalhes Técnicos:

* Calcula a **distância euclidiana** entre embeddings para medir semelhança;
* Threshold configurado em `0.35` — quanto mais próximo de `0`, maior a similaridade;
* Registra o horário de reconhecimento e emite alertas sonoros se necessário.

### 📊 Interpretação das Distâncias:

|    Distância    | Interpretação                        | Situação Típica                     |
| :-------------: | :----------------------------------- | :---------------------------------- |
| **0.00 – 0.25** | Extremamente semelhante              | Mesma imagem ou iluminação idêntica |
| **0.25 – 0.35** | Muito semelhante                     | Mesma pessoa com pequenas variações |
| **0.35 – 0.45** | Semelhante (risco de falso negativo) | Diferença de ângulo, expressão, luz |
| **0.45 – 0.60** | Limite entre mesma e outra pessoa    | Depende da base de dados            |
|    **> 0.60**   | Diferentes                           | Provavelmente pessoas distintas     |

### ⚠️ Observações:

* O novo modelo **resolveu o problema de acurácia** do sistema antigo baseado em TensorFlow;
* Agora, rostos desconhecidos **não são classificados erroneamente**;
* O desempenho ainda é um ponto de atenção (programa lento, mas funcional);
* **GPU CUDA ainda não testada** — potencial grande de aceleração futura.

---

## 📊 3. **teste_acuracia.py**

### 🔍 Função:

Executa **testes de acurácia** e gera **relatórios visuais** de desempenho do modelo, comparando os embeddings com as imagens em `test_dir`.

### 📦 Bibliotecas Utilizadas:

```python
import os
import cv2
import dlib
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
```

### ⚙️ Objetivos:

* Avaliar a **precisão e consistência** do modelo;
* Gerar gráficos e **matrizes de confusão**;
* Calcular métricas importantes como:

  * **Accuracy Score**
  * **ROC AUC**
  * **Confusion Matrix**

### 📈 Benefícios:

O uso do **Pandas** e do **Matplotlib** permite visualizar os resultados de forma intuitiva e quantitativa, facilitando ajustes finos no threshold e melhorias futuras no modelo.

---

## 🧮 Comparativo de Abordagens

| Critério                              | TensorFlow (Antigo)       | Dlib (Atual)                        |
| :------------------------------------ | :------------------------ | :---------------------------------- |
| Classificação de rostos desconhecidos | Classificava erroneamente | Rejeita adequadamente               |
| Precisão em rostos semelhantes        | Média                     | Alta                                |
| Tempo de processamento                | Mais rápido               | Mais lento                          |
| Controle de threshold                 | Limitado                  | Totalmente configurável             |
| Suporte GPU                           | Sim                       | Ainda não testado (CUDA disponível) |

---

## 🚀 Conclusão

A migração do **TensorFlow** para o **Dlib** trouxe **melhorias expressivas em acurácia e confiabilidade**, com uma nova métrica baseada em **distância euclidiana** e um **dataset mais robusto**.
Apesar do impacto no desempenho, o sistema mostra-se mais confiável e adaptável a cenários reais de reconhecimento facial.

---

## 🧠 Futuras Implementações

* [ ] Testar aceleração por GPU com **CUDA**
* [ ] Otimizar o tempo de processamento em **tempo real**
* [ ] Integrar interface gráfica para visualização dos registros
* [ ] Adicionar controle de acesso baseado em reconhecimento facial

---

### ✍️ Autores

Projeto desenvolvido por **Euclides Neto, Eduardo Henrique, Gabriel Teixeira, Samara Jovino, Klebson Apolinário e Angelo Vinícios**.
Sistema criado com foco em **segurança**, **eficiência** e **conformidade com a NR-36**.

---
