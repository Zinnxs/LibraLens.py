"""
normalizacao.py
----------------
Módulo único e compartilhado responsável por transformar os landmarks brutos
do MediaPipe Hands em um vetor de features normalizado.

IMPORTANTE: tanto `coletar_dados.py` quanto `app.py` importam esta função.
Isso garante que o modelo seja treinado e usado em INFERÊNCIA exatamente
com a mesma transformação matemática (evita o clássico bug de
"training-serving skew").
"""

from typing import List, Sequence

NUM_LANDMARKS = 21  # MediaPipe Hands sempre retorna 21 pontos por mão
NUM_FEATURES = NUM_LANDMARKS * 2  # x e y para cada ponto -> 42 features


def normalizar_landmarks(landmarks: Sequence) -> List[float]:
    """
    Recebe a lista de 21 landmarks (objetos com atributos .x e .y, no
    formato retornado por mediapipe, com valores já relativos ao frame
    [0,1]) e retorna um vetor de 42 floats normalizado pelo bounding box
    da própria mão.

    Lógica da normalização:
    1. Encontramos o bounding box da mão (min/max de x e y entre os 21 pontos).
    2. Subtraímos o canto superior-esquerdo do bbox de cada ponto
       -> torna as coordenadas RELATIVAS à mão (invariante à posição na tela).
    3. Dividimos pela largura/altura do bbox
       -> torna as coordenadas invariantes à ESCALA (distância da câmera).

    Resultado: todo valor fica entre 0.0 e 1.0, e duas pessoas fazendo o
    mesmo sinal em posições/distâncias diferentes geram vetores parecidos.
    """
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    largura = max_x - min_x
    altura = max_y - min_y

    # Evita divisão por zero no caso (raríssimo) da mão aparecer como um
    # ponto único (ex.: erro de detecção em um frame isolado).
    largura = largura if largura > 1e-6 else 1e-6
    altura = altura if altura > 1e-6 else 1e-6

    vetor_normalizado: List[float] = []
    for lm in landmarks:
        x_norm = (lm.x - min_x) / largura
        y_norm = (lm.y - min_y) / altura
        vetor_normalizado.append(x_norm)
        vetor_normalizado.append(y_norm)

    return vetor_normalizado
