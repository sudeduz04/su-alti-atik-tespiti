"""Yalnızca yerel bilgisayarda çalışan SeaClear görüntüleyicisi."""
import base64
from seaclear_isleme import balance, denoise, contrast, histogram, regions
import errno
from http.client import HTTPConnection, HTTPException
import io
import json
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from PIL import Image, ImageDraw, ImageFont, ImageOps
from seaclear_demo import (ROOT, MODEL, NAMES, LABELS, THRESHOLD, YOLO, cv2, np,
                           examples, density, comparison)

COLORS = ["#ffb543", "#46bcff", "#d8a0ff", "#49ffbf"]
lock = Lock()
assets = {}
SITE_URL = "http://localhost:8765"


def open_in_chrome():
    try:
        subprocess.run(["open", "-a", "Google Chrome", SITE_URL], check=True)
    except (OSError, subprocess.CalledProcessError):
        print(f"Google Chrome açılamadı. Site adresi {SITE_URL}", flush=True)


def jpeg(image):
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def url(image):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(image)).decode()


def annotated(image, boxes):
    copy = image.copy()
    draw = ImageDraw.Draw(copy)
    w, h = copy.size
    size = max(10, int(min(w/46, h/22)))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", size)
    occupied = []
    for x, y, right, bottom, score, cls in boxes:
        cls = int(cls)
        color = COLORS[cls]
        draw.rectangle((x, y, right, bottom), outline=color, width=max(2, size//7))
        text = LABELS[cls] + (f"  {score:.2f}".replace(".", ",") if score is not None else "")
        width = draw.textlength(text, font=font) + 14
        left = max(0, min(w-width, x))
        line = size*1.45
        top = max(0, y-line)
        for k in range(15):
            t = top + (-1)**k * ((k+1)//2)*line
            if 0 <= t <= h-line and all(abs(t-b) >= line-1 or left >= a+c or left+width <= a
                                        for a, b, c in occupied):
                top = t
                break
        occupied.append((left, top, width))
        draw.rounded_rectangle((left, top, left+width, top+line), 5, fill=color)
        draw.text((left+7, top+line/2), text, font=font, fill="#082331", anchor="lm")
    return url(copy)


def analyze(source, number=None):
    with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as src:
        if src.width*src.height > 25000000:
            raise ValueError
        image = ImageOps.exif_transpose(src).convert("RGB")
    image.thumbnail((1920, 1920))
    w, h = image.size
    rgb = np.asarray(image)
    corrected = balance(rgb)
    filtered = denoise(corrected)
    stages = [rgb, corrected, filtered, contrast(filtered), contrast(rgb)]
    photos = [Image.fromarray(stage) for stage in stages]
    sources = [url(photo) for photo in photos]
    predictions = [predict(model, photos[0], sources[0]),
                   predict(clahe_model, photos[4], sources[4]),
                   predict(model, photos[3], sources[3])]
    truth = []
    if number:
        labels = ROOT / f"data/seaclear_yolo/labels/val/sc_{number:06}.txt"
        for row in labels.read_text().splitlines():
            cls, x, y, bw, bh = map(float, row.split())
            truth.append(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h, None, cls))
    return json.dumps(dict(sources=sources, hist=[histogram(x) for x in stages],
                           predictions=predictions, labels=LABELS, truth=len(truth),
                           reference=annotated(image, truth) if number else None)).encode()


def predict(model, image, original):
    w, h = image.size
    with lock:
        boxes = model.predict(image, device="cpu", imgsz=640, conf=THRESHOLD,
                              iou=.7, verbose=False, save=False)[0].boxes.data.cpu().numpy()
    overlay = original
    heat = density(boxes, w, h)
    if heat is not None:
        field = cv2.resize(heat, (w, h))
        tint = cv2.applyColorMap(np.uint8(field*255), cv2.COLORMAP_JET)[:, :, ::-1]
        overlay = url(Image.composite(Image.blend(image, Image.fromarray(tint), .68),
                                       image, Image.fromarray(np.uint8(field > .01)*255)))
    return dict(marked=annotated(image, boxes), heat=overlay, grid=regions(boxes,w,h),
                counts=np.bincount(boxes[:,5].astype(int), minlength=4).tolist(),
                scores=[f"{LABELS[int(c)]} {v:.2f}".replace(".", ",") for v,c in boxes[:,4:]])


class Handler(BaseHTTPRequestHandler):
    def reply(self, kind, data):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply("text/html; charset=utf-8", (ROOT/"seaclear.html").read_bytes())
        elif self.path in assets:
            self.reply(*assets[self.path])
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/analiz" or self.headers.get("X-SeaClear") != "1":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 15*1024**2:
                return self.send_error(413)
            result = analyze(io.BytesIO(self.rfile.read(length)))
        except (ValueError, OSError, Image.DecompressionBombError, SyntaxError):
            return self.send_error(400)
        self.reply("application/json", result)


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        connection = HTTPConnection("127.0.0.1", 8765, timeout=2)
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            if response.status == 200 and b"<title>SeaClear " in response.read(1024):
                print(f"SeaClear zaten çalışıyor. {SITE_URL}", flush=True)
                open_in_chrome()
                raise SystemExit(0)
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()
        raise SystemExit("8765 portu kullanımda. SeaClear doğrulanamadı. Portu kontrol edin.") from None

    if not MODEL.is_file():
        raise SystemExit(f"Model eksik: {MODEL}")
    model = YOLO(str(MODEL))
    if model.names != dict(enumerate(NAMES)):
        raise SystemExit("Model sınıfları uyuşmuyor.")
    clahe_path = ROOT / "runs/seaclear_clahe_hafif_renk/weights/best.pt"
    if not clahe_path.is_file():
        raise SystemExit(f"CLAHE modeli eksik: {clahe_path}")
    clahe_model = YOLO(str(clahe_path))
    if clahe_model.names != model.names:
        raise SystemExit("CLAHE sınıfları uyuşmuyor.")
    reports = {}
    for key in ("ham", "birlesik", "test"):
        report = ROOT / f"runs/seaclear_olcum_{key}/sonuc.json"
        if report.is_file():
            reports[key] = json.loads(report.read_text())
    assets["/olcum"] = ("application/json", json.dumps(reports).encode())
    for path, number in examples():
        if path.is_file():
            with Image.open(path) as thumb:
                thumb.thumbnail((500, 300))
                assets[f"/{number}.jpg"] = ("image/jpeg", jpeg(thumb))
            assets[f"/{number}"] = ("application/json", analyze(path, number))
    with tempfile.TemporaryDirectory() as folder:
        from pathlib import Path
        assets["/grafik"] = ("image/png", comparison(Path(folder)).read_bytes())
    with server:
        print(f"SeaClear • {SITE_URL}", flush=True)
        open_in_chrome()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("SeaClear durduruldu.")
