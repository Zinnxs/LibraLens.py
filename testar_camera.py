import cv2

print("Iniciando radar de câmeras...\n")

for indice in range(5): # Vai testar as portas de 0 a 4
    # Teste 1: Backend padrão do Windows
    cap = cv2.VideoCapture(indice)
    if cap.isOpened():
        sucesso, frame = cap.read()
        if sucesso:
            print(f"🔥 SUCESSO! Câmera rodando no índice: cv2.VideoCapture({indice})")
            cap.release()
            continue
    cap.release()

    # Teste 2: Forçando o DirectShow
    cap_dshow = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if cap_dshow.isOpened():
        sucesso, frame = cap_dshow.read()
        if sucesso:
            print(f"🔥 SUCESSO! Câmera rodando no índice: cv2.VideoCapture({indice}, cv2.CAP_DSHOW)")
            cap_dshow.release()
            continue
    cap_dshow.release()

print("\nBusca finalizada.")