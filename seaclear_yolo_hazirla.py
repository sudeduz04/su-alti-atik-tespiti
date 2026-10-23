import json
import math
from pathlib import Path
from collections import Counter

proje = Path(__file__).resolve().parent
kaynak = proje / "data" / "seaclear"
bolmeler = proje / "data" / "seaclear_bolunmus"
cikti = proje / "data" / "seaclear_yolo"

# Sıra önemlidir: YOLO sınıf numaraları 0'dan başlar.
hedefler = [
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber",
]
yolo_idleri = {ad: i for i, ad in enumerate(hedefler)}

with (kaynak / "dataset.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

siniflar = {
    kayit["id"]: kayit["name"]
    for kayit in veri["categories"]
}
goruntuler = {
    kayit["id"]: kayit
    for kayit in veri["images"]
}

# Önce bütün kayıtları doğrula; sonra çıktı üret.
hazir = {}
tum_idler = set()
toplam_kirpilmis = 0
toplam_tekrar = 0

for grup in ["train", "val", "test"]:
    with (bolmeler / f"{grup}.json").open(
        "r", encoding="utf-8"
    ) as dosya:
        liste = json.load(dosya)

    if liste["target_classes"] != hedefler:
        raise ValueError("Bölme listesindeki sınıf sırası farklı.")

    kayitlar = {}

    for kayit in liste["images"]:
        gid = kayit["image_id"]

        if gid in tum_idler:
            raise ValueError(f"Tekrarlanan görüntü ID: {gid}")
        tum_idler.add(gid)

        bilgi = goruntuler[gid]
        yol = kaynak / kayit["file_name"]

        if not yol.is_file():
            raise FileNotFoundError(yol)

        if bilgi["width"] <= 0 or bilgi["height"] <= 0:
            raise ValueError(f"Geçersiz görüntü boyutu: {gid}")

        kayitlar[gid] = {
            "source": yol.resolve(),
            "width": bilgi["width"],
            "height": bilgi["height"],
            "lines": set(),
        }

    hazir[grup] = kayitlar

if tum_idler != set(goruntuler):
    raise ValueError("Bölme listeleri tüm JSON görüntülerini kapsamıyor.")

id_gruplari = {
    gid: grup
    for grup, kayitlar in hazir.items()
    for gid in kayitlar
}

for etiket in veri["annotations"]:
    ad = siniflar[etiket["category_id"]]

    if ad not in yolo_idleri:
        continue

    # Kalabalık/ignore etiketlerini sessizce normal kutuya çevirmeyelim.
    if etiket.get("iscrowd", 0) or etiket.get("ignore", 0):
        raise ValueError(
            f"Özel etiket bulundu; ayrıca incelenmeli: "
            f"{etiket.get('id')}"
        )

    gid = etiket["image_id"]
    kayit = hazir[id_gruplari[gid]][gid]
    w, h = kayit["width"], kayit["height"]

    x, y, bw, bh = map(float, etiket["bbox"])

    if not all(math.isfinite(v) for v in [x, y, bw, bh]):
        raise ValueError(f"Geçersiz koordinat: {etiket.get('id')}")

    if bw <= 0 or bh <= 0:
        raise ValueError(f"Geçersiz kutu: {etiket.get('id')}")

    x1 = max(0.0, min(float(w), x))
    y1 = max(0.0, min(float(h), y))
    x2 = max(0.0, min(float(w), x + bw))
    y2 = max(0.0, min(float(h), y + bh))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Görüntü dışında kalan kutu: {etiket.get('id')}"
        )

    if (x1, y1, x2, y2) != (x, y, x + bw, y + bh):
        toplam_kirpilmis += 1

    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    nw = (x2 - x1) / w
    nh = (y2 - y1) / h

    satir = (
        f"{yolo_idleri[ad]} "
        f"{xc:.8f} {yc:.8f} {nw:.8f} {nh:.8f}"
    )

    if satir in kayit["lines"]:
        toplam_tekrar += 1

    kayit["lines"].add(satir)

# Eski çıktılarla karışmaması için mevcut klasöre yazma.
if cikti.exists():
    raise FileExistsError(
        f"Çıktı klasörü zaten var: {cikti}\n"
        "Üzerine yazılmadı. Önce mevcut çıktıyı kontrol edelim."
    )

for grup, kayitlar in hazir.items():
    resim_klasoru = cikti / "images" / grup
    etiket_klasoru = cikti / "labels" / grup
    resim_klasoru.mkdir(parents=True)
    etiket_klasoru.mkdir(parents=True)

    sayilar = Counter()
    bos = 0

    for gid, kayit in kayitlar.items():
        # ID kullanımı, aynı adlı dosyaların çakışmasını önler.
        ad = f"sc_{gid:06d}"
        uzanti = kayit["source"].suffix.lower()

        (resim_klasoru / f"{ad}{uzanti}").symlink_to(
            kayit["source"]
        )

        satirlar = sorted(kayit["lines"])

        (etiket_klasoru / f"{ad}.txt").write_text(
            "\n".join(satirlar) + ("\n" if satirlar else ""),
            encoding="utf-8",
        )

        if not satirlar:
            bos += 1

        for satir in satirlar:
            sayilar[int(satir.split()[0])] += 1

    print(f"\n{grup.upper()}")
    print("Görüntü:", len(kayitlar))
    print("Boş hedef etiketi:", bos)

    for i, ad in enumerate(hedefler):
        print(f"  {i} | {ad}: {sayilar[i]}")

yaml_metni = (
    f"path: {json.dumps(str(cikti.resolve()), ensure_ascii=False)}\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
)

for i, ad in enumerate(hedefler):
    yaml_metni += f"  {i}: {ad}\n"

(cikti / "data.yaml").write_text(yaml_metni, encoding="utf-8")

print("\nSınıra kırpılan kutu:", toplam_kirpilmis)
print("Kaldırılan aynı YOLO etiket satırı:", toplam_tekrar)
print("Veri ayarı:", cikti / "data.yaml")