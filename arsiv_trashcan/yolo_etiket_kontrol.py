import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import yaml

proje = Path(__file__).resolve().parent
yolo_klasoru = proje / "data" / "yolo_ham"
cikti = proje / "outputs" / "yolo_etiket_kontrol"
cikti.mkdir(parents=True, exist_ok=True)

with (yolo_klasoru / "data.yaml").open(
    "r", encoding="utf-8"
) as dosya:
    isimler = yaml.safe_load(dosya)["names"]

if isinstance(isimler, list):
    isimler = dict(enumerate(isimler))
else:
    isimler = {int(k): v for k, v in isimler.items()}

sinif_numaralari = {
    ad: numara for numara, ad in isimler.items()
}

hatalar = []
ornekler = {}
nesne_sayilari = Counter()
goruntu_sayisi = 0

# 1. Eğitim ve doğrulama etiketlerini sayısal olarak karşılaştır.
for bolum in ["train", "val"]:
    with (proje / "data" / "bolunmus" / f"{bolum}.json").open(
        "r", encoding="utf-8"
    ) as dosya:
        veri = json.load(dosya)

    for bilgi in veri["goruntuler"]:
        goruntu_sayisi += 1
        ad = Path(bilgi["dosya"]).stem
        etiket_yolu = yolo_klasoru / "labels" / bolum / f"{ad}.txt"

        if not etiket_yolu.is_file():
            hatalar.append(f"Eksik etiket: {etiket_yolu}")
            continue

        w = bilgi["genislik"]
        h = bilgi["yukseklik"]

        # Kaynak JSON kutularını YOLO biçimine çevir.
        beklenen = []

        for atik in bilgi["atiklar"]:
            x, y, bw, bh = atik["bbox"]

            x1 = max(0, min(w, x))
            y1 = max(0, min(h, y))
            x2 = max(0, min(w, x + bw))
            y2 = max(0, min(h, y + bh))

            beklenen.append([
                sinif_numaralari[atik["sinif"]],
                (x1 + x2) / (2 * w),
                (y1 + y2) / (2 * h),
                (x2 - x1) / w,
                (y2 - y1) / h
            ])

            nesne_sayilari[atik["sinif"]] += 1

        # Eğitimde kullanılan TXT dosyasını oku.
        okunan = []

        for satir in etiket_yolu.read_text(
            encoding="utf-8"
        ).splitlines():
            if not satir.strip():
                continue

            degerler = [float(v) for v in satir.split()]

            if len(degerler) != 5:
                raise ValueError(f"Geçersiz etiket satırı: {etiket_yolu}")

            okunan.append(degerler)

        # Sıralama farklarını önlemek için iki listeyi de sırala.
        beklenen = sorted(beklenen)
        okunan = sorted(okunan)

        ayni = len(beklenen) == len(okunan)

        if ayni and beklenen:
            ayni = np.allclose(
                np.array(beklenen),
                np.array(okunan),
                atol=1e-6,
                rtol=0
            )

        if not ayni:
            hatalar.append(f"JSON/TXT uyuşmazlığı: {bolum}/{ad}")

        # Görsel kontrol için her sınıftan bir eğitim örneği al.
        if bolum == "train":
            for atik in bilgi["atiklar"]:
                sinif = atik["sinif"]

                if sinif not in ornekler:
                    ornekler[sinif] = (bilgi, etiket_yolu)

print("Kontrol edilen görüntü:", goruntu_sayisi)
print("Uyuşmazlık sayısı:", len(hatalar))

for hata in hatalar[:20]:
    print("-", hata)

# Kontrol sonucunu metin olarak da sakla.
(cikti / "kontrol_sonucu.txt").write_text(
    f"Kontrol edilen görüntü: {goruntu_sayisi}\n"
    f"Uyuşmazlık sayısı: {len(hatalar)}\n"
    + "\n".join(hatalar),
    encoding="utf-8"
)

# 2. Her sınıftan bir örnekte doğrudan TXT kutularını çiz.
for sinif, (bilgi, etiket_yolu) in sorted(ornekler.items()):
    kaynak_yolu = proje / bilgi["dosya"]

    # Eğitimde kullanılan kopyayı aç.
    goruntu_yolu = (
        yolo_klasoru / "images" / "train" / kaynak_yolu.name
    )
    resim = cv2.imread(str(goruntu_yolu))

    if resim is None:
        raise ValueError(f"Görüntü okunamadı: {goruntu_yolu}")

    h, w = resim.shape[:2]

    if (w, h) != (bilgi["genislik"], bilgi["yukseklik"]):
        raise ValueError(f"Görüntü boyutu uyuşmuyor: {goruntu_yolu}")

    fig, eksen = plt.subplots(figsize=(10, 6))
    eksen.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))

    for satir in etiket_yolu.read_text(
        encoding="utf-8"
    ).splitlines():
        if not satir.strip():
            continue

        no, cx, cy, bw, bh = map(float, satir.split())
        ad = isimler[int(no)]

        # YOLO koordinatlarını yeniden piksele çevir.
        kutu_w = bw * w
        kutu_h = bh * h
        x = cx * w - kutu_w / 2
        y = cy * h - kutu_h / 2

        renk = "yellow" if ad == sinif else "cyan"

        eksen.add_patch(
            Rectangle(
                (x, y), kutu_w, kutu_h,
                edgecolor=renk,
                facecolor="none",
                linewidth=2
            )
        )

        eksen.text(
            x, max(0, y - 3), ad,
            fontsize=8,
            color="black",
            backgroundcolor=renk
        )

    eksen.set_title(f"TXT etiketleri — hedef sınıf: {sinif}")
    eksen.set_xlim(-0.5, w - 0.5)
    eksen.set_ylim(h - 0.5, -0.5)
    eksen.axis("off")

    fig.tight_layout()
    fig.savefig(cikti / f"{sinif}.png", dpi=150)
    plt.close(fig)

print("\nGörsel kontroller kaydedildi:", cikti)

if not hatalar:
    print("JSON → YOLO dönüşümü sayısal olarak tutarlı.")