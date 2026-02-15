import cv2
import random
import time
import numpy as np
from roboflow import Roboflow

# --- Roboflow API Bağlantısı ---
rf = Roboflow(api_key="UHHjDJFDg59df3BLs68I")
project = rf.workspace().project("rock-paper-scissors-sxsw")
model = project.version(14).model

# --- Oyun Değişkenleri ---
# Roboflow'dan gelen isimleri Türkçe'ye çevirmek için bir sözlük (dictionary)
turkce_ceviriler = {
    "Rock": "Tas",
    "Paper": "Kagit",
    "Scissors": "Makas",
    "Belirsiz": "Belirsiz"
}

choices = ["Rock", "Paper", "Scissors"]
countdown_time = 3 
game_state = "waiting" 
user_choice_raw = None
computer_choice = None
winner = "Hazir misin?"
score = {"user": 0, "computer": 0}
pencere_adi = "Tas Kagit Makas Oyunu"

# --- Resimleri Yükle (Soldaki panel için) ---
# Resimlerin klasörde olduğundan emin ol!
pc_images = {
    "Rock": cv2.imread("rock.png"),
    "Paper": cv2.imread("paper.png"),
    "Scissors": cv2.imread("scissors.png"),
    "waiting": cv2.imread("waiting.jpg")
}

# --- Kamerayı Başlat ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera acilamadi!")
    exit()

cv2.namedWindow(pencere_adi)

while True:
    ret, frame = cap.read()
    if not ret: break

    # Çıkış Kontrolleri
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or cv2.getWindowProperty(pencere_adi, cv2.WND_PROP_VISIBLE) < 1:
        break

    frame = cv2.flip(frame, 1) # Kamera görüntüsünü aynala
    h, w, _ = frame.shape
    
    # Sol panel için kamerayla aynı yükseklikte siyah bir alan oluştur (300px genişlik)
    sidebar_w = 300
    sidebar = np.zeros((h, sidebar_w, 3), dtype=np.uint8)

    def put_text(img, text, pos, scale=0.7, color=(255, 255, 255), thickness=2):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    # --- Oyun Mantığı ---
    current_pc_img = pc_images["waiting"]

    if game_state == "waiting":
        put_text(frame, "BASLATMAK ICIN SPACE TUSUNA BAS!", (50, 50), 0.8, (0, 255, 0), 2)
        if key == ord(' '):
            game_state = "countdown"
            start_time = time.time()

    elif game_state == "countdown":
        elapsed = time.time() - start_time
        remaining = countdown_time - int(elapsed)
        if remaining > 0:
            put_text(frame, str(remaining), (w//2, h//2), 3, (0, 0, 255), 5)
        else:
            game_state = "result"
            computer_choice = random.choice(choices)
            cv2.imwrite("temp_hand.jpg", frame)
            
            try:
                prediction = model.predict("temp_hand.jpg", confidence=10).json()
                if len(prediction['predictions']) > 0:
                    best = max(prediction['predictions'], key=lambda x: x['confidence'])
                    user_choice_raw = best['class']
                else:
                    user_choice_raw = "Belirsiz"
            except:
                user_choice_raw = "Hata"

            # Kazanma Kontrolü
            if user_choice_raw == computer_choice:
                winner = "BERABERE!"
            elif (user_choice_raw == "Rock" and computer_choice == "Scissors") or \
                 (user_choice_raw == "Paper" and computer_choice == "Rock") or \
                 (user_choice_raw == "Scissors" and computer_choice == "Paper"):
                winner = "SEN KAZANDIN!"
                score['user'] += 1
            else:
                winner = "PC KAZANDI!"
                score['computer'] += 1
            
            start_time = time.time()

    elif game_state == "result":
        # PC'nin hamlesine göre resmi seç
        current_pc_img = pc_images[computer_choice]
        
        # Alt bilgi metni (Örn: PC Tas - Sen Kagit yaptin)
        sen_tr = turkce_ceviriler.get(user_choice_raw, "Bilinmiyor")
        pc_tr = turkce_ceviriler.get(computer_choice, "Bilinmiyor")
        bilgi = f"PC {pc_tr} - SEN {sen_tr} yaptin."
        put_text(frame, bilgi, (20, h - 60), 0.6, (255, 255, 0), 2)
        put_text(frame, winner, (20, h - 20), 1, (0, 255, 255), 3)

        if time.time() - start_time > 3:
            game_state = "waiting"

    # --- Görsel Birleştirme ---
    # Sol panel (Sidebar) içeriği
    put_text(sidebar, "PC HAMLESI:", (10, 40), 0.6, (200, 200, 200), 1)
    
    # PC Resmini sidebar'a yerleştir (boyutlandırarak)
    if current_pc_img is not None:
        resized_img = cv2.resize(current_pc_img, (280, 280))
        sidebar[60:340, 10:290] = resized_img
    
    put_text(sidebar, f"SKOR", (10, 380), 0.8, (255, 255, 255), 2)
    put_text(sidebar, f"SEN: {score['user']}", (10, 410), 0.7, (0, 255, 0), 2)
    put_text(sidebar, f"PC: {score['computer']}", (10, 440), 0.7, (0, 0, 255), 2)

    # Sidebar ve Kamerayı yan yana birleştir
    combined_frame = np.hstack((sidebar, frame))

    cv2.imshow(pencere_adi, combined_frame)

cap.release()
cv2.destroyAllWindows()