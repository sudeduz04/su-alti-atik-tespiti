from pathlib import Path

import cv2
import numpy as np
import matplotlib

print("Kütüphaneler başarıyla yüklendi.")
print("OpenCV sürümü:", cv2.__version__)
print("NumPy sürümü:", np.__version__)
print("Matplotlib sürümü:", matplotlib.__version__)

# Yolu, bu Python dosyasının bulunduğu klasörden başlayarak oluştur.
proje_klasoru = Path(__file__).resolve().parent
veri_klasoru = proje_klasoru / "data" / "dataset" / "material_version"

etiket_dosyasi = veri_klasoru / "instances_train_trashcan.json"

if etiket_dosyasi.exists():
    print("\nVeri setinin etiket dosyası bulundu. Hazırız!")
else:
    print("\nKütüphaneler hazır fakat etiket dosyası bulunamadı.")
    print("Dosyanın olması gereken yer:")
    print(etiket_dosyasi)