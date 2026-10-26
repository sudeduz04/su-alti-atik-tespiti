import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

proje = Path(__file__).resolve().parent
veri = proje / "data" / "seaclear_yolo"
cikti = proje / "outputs" / "seaclear_clahe"
cikti.mkdir(parents=True, exist_ok=True)

siniflar = [
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber",
]

resimler = {
    yol.stem: yol
    for yol in (veri / "images" / "train").iterdir()
    if yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

adaylar = {i: [] for i in range(len(siniflar))}

for yol in sorted((veri / "labels" / "train").glob("*.txt")):
    bulunanlar = {
        int(satir.split()[0])
        for satir in yol.read_text().splitlines()
        if satir.strip()
    }

    for sinif_id in bulunanlar:
        adaylar[sinif_id].append(yol.stem)

rastgele = random.Random(42)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for sinif_id, sinif_adi in enumerate(siniflar):
    secilenler = rastgele.sample(
        adaylar[sinif_id],
        min(3, len(adaylar[sinif_id]))
    )

    if not secilenler:
        raise ValueError(f"Örnek bulunamadı: {sinif_adi}")

    fig, eksenler = plt.subplots(
        len(secilenler), 2,
        figsize=(16, 4.5 * len(secilenler)),
        squeeze=False
    )

    for satir, goruntu_adi in enumerate(secilenler):
        yol = resimler[goruntu_adi]
        ham = cv2.imread(str(yol))

        if ham is None:
            raise ValueError(f"Görüntü okunamadı: {yol}")

        # Yalnızca LAB renk uzayının aydınlık kanalını işle.
        lab = cv2.cvtColor(ham, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        yeni_l = clahe.apply(l)

        iyilestirilmis = cv2.cvtColor(
            cv2.merge((yeni_l, a, b)),
            cv2.COLOR_LAB2BGR
        )

        for sutun, (baslik, resim) in enumerate([
            ("Ham", ham),
            ("CLAHE", iyilestirilmis),
        ]):
            eksen = eksenler[satir, sutun]
            eksen.imshow(
                cv2.cvtColor(resim, cv2.COLOR_BGR2RGB)
            )
            eksen.set_title(f"{baslik} | {goruntu_adi}")
            eksen.axis("off")

    fig.suptitle(
        f"{sinif_adi} — Ham / CLAHE karşılaştırması",
        fontsize=15
    )
    fig.tight_layout()

    sonuc = cikti / f"{sinif_adi}_karsilastirma.png"
    fig.savefig(sonuc, dpi=130)
    plt.close(fig)

    print("Kaydedildi:", sonuc)