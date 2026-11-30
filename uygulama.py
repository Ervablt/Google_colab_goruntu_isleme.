import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. TEMEL GÖRÜNTÜ İŞLEME (4 İŞLEM)
img = cv2.imread("lena.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (15, 15), 0)
edges = cv2.Canny(blur, 50, 150)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 2. NESNE TAKİBİ (OBJECT TRACKING)
for i, x_konum in enumerate([50, 140, 230]):
    kare = np.zeros((180, 300, 3), dtype=np.uint8)
    cv2.circle(kare, (x_konum, 90), 22, (255, 200, 0), -1)
    cv2.rectangle(kare, (x_konum-28, 62), (x_konum+28, 118), (0, 255, 0), 2)

# 3. OCR KARAKTER TESPİTİ (ÖN İŞLEME & KONTUR ANALİZİ)
belge = np.ones((140, 520), dtype=np.uint8) * 255
cv2.putText(belge, "NEXOVA OCR TEST", (35, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
_, esiklenmis = cv2.threshold(belge, 127, 255, cv2.THRESH_BINARY_INV)
konturlar, _ = cv2.findContours(esiklenmis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 4. YÜZ ALGILAMA (HAAR CASCADE)
yuz_bulucu = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
yuzler = yuz_bulucu.detectMultiScale(gray, 1.1, 4)