import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import mediapipe as mp

# Configura o tema do aplicativo
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class AppLibras(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configurações da Janela
        self.title("Tradutor de Libras IA")
        self.geometry("900x600")

        # Configura o MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.mp_draw = mp.solutions.drawing_utils

        # ---- LAYOUT DA TELA ----
        # Cria um painel lateral (Sidebar)
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.pack(side="left", fill="y")

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="Libras IA 🤖", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(padx=20, pady=(20, 30))

        self.btn_iniciar = ctk.CTkButton(self.sidebar_frame, text="Ligar Câmera", command=self.ligar_camera)
        self.btn_iniciar.pack(padx=20, pady=10)

        self.btn_parar = ctk.CTkButton(self.sidebar_frame, text="Desligar Câmera", command=self.desligar_camera, fg_color="red", hover_color="darkred")
        self.btn_parar.pack(padx=20, pady=10)

        # Letra Prevista no Menu Lateral
        self.texto_previsao = ctk.CTkLabel(self.sidebar_frame, text="Letra:\n-", font=ctk.CTkFont(size=40, weight="bold"), text_color="yellow")
        self.texto_previsao.pack(padx=20, pady=50)

        # Área principal (Onde vai ficar o vídeo)
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.pack(side="right", fill="both", expand=True, padx=20, pady=20)

        self.video_label = ctk.CTkLabel(self.video_frame, text="A câmera está desligada.")
        self.video_label.pack(expand=True)

        # Variáveis de controle da câmera
        self.cap = None
        self.camera_ligada = False

    # ---- FUNÇÕES DO APP ----
    def ligar_camera(self):
        if not self.camera_ligada:
            # ATENÇÃO: Troque o 0 abaixo pelo link do IP Webcam se estiver usando celular!
            self.cap = cv2.VideoCapture(0)
            self.camera_ligada = True
            self.atualizar_video() # Inicia o loop do vídeo

    def desligar_camera(self):
        self.camera_ligada = False
        if self.cap:
            self.cap.release()
        self.video_label.configure(image="", text="A câmera está desligada.")

    def atualizar_video(self):
        if self.camera_ligada and self.cap.isOpened():
            sucesso, frame = self.cap.read()
            if sucesso:
                frame = cv2.flip(frame, 1) # Efeito espelho
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Processa a mão com o MediaPipe
                resultado = self.hands.process(frame_rgb)
                if resultado.multi_hand_landmarks:
                    for hand_landmarks in resultado.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                        # No futuro, o código de prever a letra entra aqui!

                # Converte o frame do OpenCV para um formato que o aplicativo aceita
                img_atual = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_atual)
                img_tk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(640, 480))
                
                # Joga a imagem na tela
                self.video_label.configure(image=img_tk, text="")
            
            # Chama essa mesma função de novo após 10 milissegundos (ilusão de vídeo)
            self.after(10, self.atualizar_video)

if __name__ == "__main__":
    app = AppLibras()
    app.mainloop()