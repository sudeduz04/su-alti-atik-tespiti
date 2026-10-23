import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO

proje = Path(__file__).resolve().parent

model = YOLO(
    str(proje / "runs" / "ham_baslangic-2" / "weights" / "best.pt")
)

with (proje / "data" / "bolunmus" / "val.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

dosya_adlari = {
    "vid_000107_frame0000010.jpg",
    "vid_000331_frame0000277.jpg"
}

hedef = proje / "outputs" / "gercek_ve_tahmin"
hedef.mkdir(parents=True, exist_ok=True)

for bilgi in veri["goruntuler"]:
    yol = proje / bilgi["dosya"]

    if yol.name not in dosya_adlari:
        continue

    resim = cv2.imread(str(yol))

    if resim is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")

    sonuc = model.predict(
        source=resim,
        conf=0.10,
        imgsz=640,
        device="cpu",
        verbose=False
    )[0]

    fig, eksenler = plt.subplots(1, 2, figsize=(14, 6))

    # Solda gerçek atık etiketleri
    eksenler[0].imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))

    print(f"\n{yol.name} — GERÇEK ETİKETLER")

    for atik in bilgi["atiklar"]:
        x, y, w, h = atik["bbox"]
        ad = atik["sinif"]
        print(ad, atik["bbox"])

        eksenler[0].add_patch(
            Rectangle(
                (x, y), w, h,
                edgecolor="yellow",
                facecolor="none",
                linewidth=2
            )
        )
        eksenler[0].text(
            x, max(0, y - 3), ad,
            fontsize=8,
            color="black",
            backgroundcolor="yellow"
        )

    # Sağda modelin tahminleri
    tahmin_resmi = sonuc.plot()
    eksenler[1].imshow(
        cv2.cvtColor(tahmin_resmi, cv2.COLOR_BGR2RGB)
    )

    eksenler[0].set_title("Gerçek etiketler")
    eksenler[1].set_title("Model tahminleri — eşik 0.10")

    for eksen in eksenler:
        eksen.axis("off")

    fig.suptitle(yol.name)
    fig.tight_layout()
    fig.savefig(hedef / f"{yol.stem}_karsilastirma.png", dpi=150)
    plt.close(fig)

print("\nKarşılaştırmalar kaydedildi:", hedef)