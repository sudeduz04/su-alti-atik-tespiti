"""SeaClear ham modelinin tek görüntü ve sunum demosu."""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "runs/seaclear_ham_hafif_renk/weights/best.pt"
NAMES = ["can_metal", "bottle_plastic", "bottle_glass", "tire_rubber"]
LABELS = ["Metal kutu", "Plastik şişe", "Cam şişe", "Lastik"]
COLORS = ["#ffbd59", "#78e7ff", "#fba8ff", "#66ffc2"]
THRESHOLD = 0.25


def density(boxes, width, height):
    if not len(boxes):
        return None
    grid = np.zeros((360, 640), np.float32)
    for x, y, right, bottom, *_ in boxes:
        row = int((y + bottom) * 180 / height)
        col = int((x + right) * 320 / width)
        grid[min(row, 359), min(col, 639)] += 1
    blurred = cv2.GaussianBlur(grid, (0, 0), 24, borderType=cv2.BORDER_CONSTANT)
    return blurred / blurred.max()


def examples():
    rows = json.loads((ROOT / "data/seaclear_bolunmus/val.json").read_text())["images"]
    by_id = {row["image_id"]: row for row in rows}
    for number in (3889, 3669, 3665, 3626):
        row = by_id[number]
        yield ROOT / "data/seaclear" / row["file_name"], number


def report(path, number, model, device, folder):
    with Image.open(path) as src:
        rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
    h, w = rgb.shape[:2]
    result = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), device=device,
                           imgsz=640, conf=THRESHOLD, iou=0.7, verbose=False, save=False)[0]
    boxes = result.boxes.data.cpu().numpy()
    counts = np.bincount(boxes[:, 5].astype(int), minlength=4)
    heat = density(boxes, w, h)
    title = f"Jakljan  /  Doğrulama {number}" if number else path.name
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), facecolor="#071e2b")
    fig.subplots_adjust(left=.035, right=.965, bottom=.12, top=.88, wspace=.055, hspace=.22)
    fig.text(.035, .94, "SeaClear   /   " + title[:60], color="white", size=21, weight="bold")
    fig.text(.965, .94, f"YOLO11n   •   Ham model   •   Güven eşiği {THRESHOLD:.2f}",
             ha="right", color="#98eddc", size=15)
    original, pred, reference, overlay = axes.flat
    for ax, caption in zip(axes.flat, ["Orijinal", f"Model tahmini   /   {len(boxes)} kutu",
                                      "Veri seti etiketleri" if number else "Sınıf başına tahmin",
                                      "Tahmin merkezlerinin yoğunluğu"]):
        ax.axis("off")
        ax.set_title(caption, loc="left", color="white", size=15, pad=8)
        if ax != reference or number:
            ax.imshow(rgb)
            ax.set_autoscale_on(False)

    occupied = {pred: [], reference: []}

    def draw(ax, x, y, bw, bh, cls, score=""):
        ax.add_patch(Rectangle((x, y), bw, bh, fill=False, ec=COLORS[cls], lw=2))
        # Yakın kutularda yazıyı boş bir satıra taşı.
        left = min(x, .70*w)
        top = max(y, .07*h)
        for step in range(16):
            candidates = [top-step*.07*h, top+step*.07*h]
            free = [v for v in candidates if .06*h <= v <= h and all(
                abs(left-u) > .30*w or abs(v-t) > .065*h for u, t in occupied[ax])]
            if free:
                top = free[0]
                break
        occupied[ax].append((left, top))
        if abs(top-y) > .07*h:
            ax.plot([left, x], [top, y], color=COLORS[cls], lw=1)
        ax.text(left, top, LABELS[cls]+score, size=11, va="bottom",
                color="#061920", weight="bold", backgroundcolor=COLORS[cls])

    for x, y, x2, y2, score, cls in boxes:
        draw(pred, x, y, x2-x, y2-y, int(cls), f"  {score:.2f}")
    if number:
        labels = ROOT / f"data/seaclear_yolo/labels/val/sc_{number:06}.txt"
        lines = labels.read_text().splitlines()
        for line in lines:
            cls, x, y, bw, bh = map(float, line.split())
            draw(reference, (x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h, int(cls))
        if not lines:
            reference.set_title("Dört hedef sınıf için etiket yok", loc="left", color="white")
    else:
        for i, name in enumerate(LABELS):
            reference.text(.05, .8-i*.2, f"{name}    {counts[i]}", color=COLORS[i], size=20)
    if heat is None:
        overlay.text(.5, .5, "Tespit bulunamadı", transform=overlay.transAxes,
                     ha="center", color="white", size=18, backgroundcolor="#071e2b")
    else:
        overlay.imshow(heat, extent=(-.5,w-.5,h-.5,-.5), cmap="jet", vmin=0, vmax=1,
                       alpha=np.where(heat > .01, .68, 0))
    summary = "      ".join(f"{name}  {n}" for name, n in zip(LABELS, counts))
    fig.text(.035, .071, f"Tahminler      {summary}", color="#98eddc", size=16)
    note = ("Mavi düşük, sarı orta-yüksek, kırmızı en yoğun alan. Ölçek kareye özeldir, kareler karşılaştırılamaz."
            if heat is not None else "Eşiği geçen kutu yok. Bu, görüntüde atık olmadığı anlamına gelmez.")
    fig.text(.035, .03, note + " Coğrafi harita değildir.", color="white", size=13)
    output = folder / f"{number or 'analiz'}.png"
    fig.savefig(output, dpi=120)
    plt.close(fig)
    print(output, summary)
    return output


def comparison(folder):
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#071e2b")
    ax.set_facecolor("#071e2b")
    for key, name, color in [("ham", "Ham", "#66ffc2"), ("clahe", "CLAHE", "#ffbd59")]:
        with (ROOT / f"runs/seaclear_{key}_hafif_renk/results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(r["epoch"]) for r in rows]
        scores = [100*float(r["metrics/mAP50(B)"]) for r in rows]
        ax.plot(epochs, scores, "o-", label=name, color=color, lw=3, ms=9)
        peak = max(scores)
        ax.annotate(f"%{peak:.2f}".replace(".", ","), (epochs[scores.index(peak)], peak),
                    xytext=(0, 12), textcoords="offset points", ha="center", color=color, size=15)
    ax.set_title("Jakljan   /   Doğrulama mAP50 (%)", loc="left", color="white", size=20, pad=18)
    ax.set_xlabel("Eğitim turu", color="white", size=14)
    ax.set_xticks(epochs)
    ax.set_ylim(0, 30)
    ax.tick_params(colors="white", labelsize=13)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="lower left", fontsize=14)
    output = folder / "deneyler.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("foto", nargs="?", type=Path)
    group.add_argument("--sunum", action="store_true", help="Dört doğrulama örneğini hazırla")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--acma", action="store_true", help="Önizleme'yi açmadan kaydet")
    args = parser.parse_args()
    if not MODEL.is_file():
        raise SystemExit(f"Ham model bulunamadı. Yedekten geri yükleyin: {MODEL}")
    if args.sunum:
        inputs = examples()
    else:
        path = args.foto
        if not path:
            dialog = subprocess.run(
                ["osascript", "-e", 'POSIX path of (choose file with prompt "Su altı fotoğrafı seç" of type {"public.image"})'],
                capture_output=True, text=True)
            if dialog.returncode:
                if "-128" in dialog.stderr:
                    return
                raise SystemExit(dialog.stderr)
            path = Path(dialog.stdout.rstrip("\n"))
        inputs = [(path, None)]
    device = "mps" if not args.cpu and torch.backends.mps.is_available() else "cpu"
    print("Cihaz", device)
    model = YOLO(str(MODEL))
    if model.names != dict(enumerate(NAMES)):
        raise SystemExit("Modelin sınıf sırası SeaClear ile uyuşmuyor.")
    base = ROOT / "outputs/demo"
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=base))
    files = [report(path, number, model, device, folder) for path, number in inputs]
    if args.sunum:
        files.insert(0, comparison(folder))
    if not args.acma:
        subprocess.run(["open", "-a", "Preview", *files], check=True)


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Dosya işlemi başarısız: {error}")
