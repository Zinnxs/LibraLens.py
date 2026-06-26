"""
app.py
-------
Carrega `modelo_libras.p`, abre a webcam, detecta a mão com MediaPipe,
normaliza os landmarks (MESMA lógica de coletar_dados.py, via
normalizacao.py) e usa o RandomForest para prever a letra em tempo real.

Exibe:
- O esqueleto da mão desenhado pelo MediaPipe.
- A letra prevista em destaque.
- Uma barra de confiança (probabilidade) da previsão.
"""

from __future__ import annotations

import pickle
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from normalizacao import normalizar_landmarks

MODEL_PATH = "modelo_libras.p"
CAM_INDEX = 0


def carregar_modelo(caminho: str):
    """Carrega o dict {'modelo': ..., 'classes': ...} salvo via pickle."""
    try:
        with open(caminho, "rb") as f:
            dados = pickle.load(f)
        return dados["modelo"], dados["classes"]
    except FileNotFoundError:
        print(f"Erro: '{caminho}' não encontrado. Execute treinar_modelo.py antes.")
        return None, None
    except (pickle.UnpicklingError, KeyError) as e:
        print(f"Erro ao carregar o modelo: {e}")
        return None, None


def prever_letra(
    modelo, vetor_features: np.ndarray
) -> Tuple[str, float]:
    """
    Roda a predição e retorna (letra_prevista, confianca[0..1]).
    Usa predict_proba para extrair a probabilidade da classe escolhida,
    que vira a "barra de confiança" exibida na tela.
    """
    probabilidades = modelo.predict_proba(vetor_features)[0]
    indice_classe = int(np.argmax(probabilidades))
    letra = modelo.classes_[indice_classe]
    confianca = float(probabilidades[indice_classe])
    return letra, confianca


def desenhar_barra_confianca(
    frame: np.ndarray, confianca: float, x: int = 10, y: int = 100
) -> None:
    """Desenha uma barra horizontal proporcional à confiança da previsão."""
    largura_max = 200
    altura_barra = 20

    largura_atual = int(largura_max * confianca)

    # fundo cinza (barra "vazia")
    cv2.rectangle(frame, (x, y), (x + largura_max, y + altura_barra), (80, 80, 80), -1)
    # cor varia de vermelho (baixa confiança) a verde (alta confiança)
    cor = (0, int(255 * confianca), int(255 * (1 - confianca)))
    cv2.rectangle(frame, (x, y), (x + largura_atual, y + altura_barra), cor, -1)
    cv2.rectangle(frame, (x, y), (x + largura_max, y + altura_barra), (255, 255, 255), 1)

    cv2.putText(
        frame,
        f"{confianca * 100:.1f}%",
        (x + largura_max + 10, y + altura_barra - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )


def main() -> None:
    modelo, classes = carregar_modelo(MODEL_PATH)
    if modelo is None:
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture('http://172.21.98.213:8080/video')
    if not cap.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        return

    print("Pressione 'Q' para sair.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Aviso: falha ao ler frame da webcam. Tentando novamente...")
                continue

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                resultado = hands.process(frame_rgb)
            except Exception as e:
                # Se o MediaPipe falhar nesse frame específico, seguimos sem travar.
                print(f"Erro no processamento do MediaPipe: {e}")
                resultado = None

            letra_prevista: Optional[str] = None
            confianca: float = 0.0

            mao_detectada = (
                resultado is not None
                and resultado.multi_hand_landmarks is not None
                and len(resultado.multi_hand_landmarks) > 0
            )

            if mao_detectada:
                landmarks = resultado.multi_hand_landmarks[0]

                mp_drawing.draw_landmarks(
                    frame,
                    landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                try:
                    features = normalizar_landmarks(landmarks.landmark)
                    vetor = np.array(features, dtype=np.float32).reshape(1, -1)
                    letra_prevista, confianca = prever_letra(modelo, vetor)
                except Exception as e:
                    # Qualquer erro de inferência não deve derrubar o app.
                    print(f"Erro na predição: {e}")
                    letra_prevista = None

            # --- Overlay ---
            if letra_prevista is not None:
                cv2.putText(
                    frame,
                    letra_prevista,
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2.2,
                    (0, 255, 0),
                    4,
                )
                desenhar_barra_confianca(frame, confianca)
            else:
                cv2.putText(
                    frame,
                    "Nenhuma mao detectada",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow("Tradutor de Libras - Tempo Real", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
