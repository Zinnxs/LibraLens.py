"""
coletar_dados.py
-----------------
Abre a webcam, detecta a mão com MediaPipe Hands, normaliza os landmarks
(bounding box, ver normalizacao.py) e grava amostras rotuladas em
`dataset.csv`.

Fluxo de uso:
1. Execute o script.
2. Digite no terminal a letra que você vai sinalizar (ex: "A").
3. Posicione a mão na frente da câmera.
4. Pressione 'R' para iniciar/pausar a gravação contínua de frames
   daquela letra (várias amostras por segundo enquanto estiver "ON").
5. Pressione 'N' para trocar a letra atual sem fechar o programa.
6. Pressione 'Q' para sair.

Cada linha do CSV: 42 floats (landmarks normalizados) + 1 coluna `label`.
"""

from __future__ import annotations

import csv
import os
from typing import List, Optional

import cv2
import mediapipe as mp

from normalizacao import normalizar_landmarks, NUM_FEATURES

CSV_PATH = "dataset.csv"
CAM_INDEX = 0


def garantir_csv_com_header(caminho: str, num_features: int) -> None:
    """Cria o arquivo CSV com cabeçalho se ele ainda não existir."""
    if os.path.exists(caminho):
        return
    header = [f"x{i}" for i in range(num_features)] + ["label"]
    with open(caminho, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)


def salvar_amostra(caminho: str, features: List[float], label: str) -> None:
    """Adiciona uma linha (features + label) ao CSV."""
    with open(caminho, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*features, label])


def main() -> None:
    garantir_csv_com_header(CSV_PATH, NUM_FEATURES)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture('http://172.21.98.157:8080/video')  # 0 = webcam padrão, 1 = webcam externa, etc.
    if not cap.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        return

    letra_atual: str = input(
        "Digite a primeira letra que você vai sinalizar (ex: A): "
    ).strip().upper()

    gravando: bool = False
    contador_amostras: int = 0

    print("\nControles: [R] inicia/pausa gravação | [N] trocar letra | [Q] sair\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # Frame inválido (ex: webcam desconectou) -> não derruba o app.
                print("Aviso: falha ao ler frame da webcam. Tentando novamente...")
                continue

            frame = cv2.flip(frame, 1)  # espelha para efeito "espelho"
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            resultado = hands.process(frame_rgb)

            mao_detectada: bool = (
                resultado.multi_hand_landmarks is not None
                and len(resultado.multi_hand_landmarks) > 0
            )

            if mao_detectada:
                landmarks = resultado.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, landmarks, mp_hands.HAND_CONNECTIONS
                )

                if gravando:
                    try:
                        features = normalizar_landmarks(landmarks.landmark)
                        salvar_amostra(CSV_PATH, features, letra_atual)
                        contador_amostras += 1
                    except Exception as e:
                        # Nunca deixamos um erro de normalização derrubar o loop.
                        print(f"Erro ao normalizar/salvar amostra: {e}")

            # --- Overlay de status na tela ---
            status_cor = (0, 0, 255) if gravando else (0, 255, 0)
            status_texto = "GRAVANDO" if gravando else "PAUSADO"
            cv2.putText(
                frame,
                f"Letra: {letra_atual} | {status_texto} | Amostras: {contador_amostras}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_cor,
                2,
            )
            if not mao_detectada:
                cv2.putText(
                    frame,
                    "Nenhuma mao detectada",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow("Coleta de Dados - Libras", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("r"):
                gravando = not gravando
                contador_amostras = 0  # reseta contador a cada novo ciclo de gravação
            elif tecla == ord("n"):
                gravando = False
                nova_letra = input("Nova letra: ").strip().upper()
                if nova_letra:
                    letra_atual = nova_letra
                    contador_amostras = 0

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinalizado. Dataset salvo/atualizado em '{CSV_PATH}'.")


if __name__ == "__main__":
    main()
