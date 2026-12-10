"""Masaüstü arayüzü: "Görsel Seç" ile bilgisayardan bir görsel seçilir, eğitilmiş tüm modellerle
değerlendirilir ve sonuçlar tablo + grafik olarak karşılaştırmalı gösterilir.

Yuvarlak köşeli kartlar, renkli etiketler ve gölgeler Tk bileşenleriyle yapılamadığı için pencerenin
tamamı Pillow ile ekran ölçeğine uygun piksel boyutunda çizilir ve tek bir Canvas'ta gösterilir;
düğmeler bu çizim üzerindeki tıklanabilir bölgelerdir.
"""
import json
import threading
import time
import tkinter as tk
from functools import lru_cache
from math import cos, radians, sin
from pathlib import Path
from tkinter import filedialog, messagebox

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageTk  # noqa: E402

from . import config  # noqa: E402
from .data import load_rgb, resize_center_crop  # noqa: E402
from .predict import IMG_EXT, load_predictors  # noqa: E402

# --- renkler ---------------------------------------------------------------------------
BG_TOP, BG_BOTTOM = (244, 245, 252), (234, 236, 248)
CARD, CARD_BORDER = "#FFFFFF", "#E5E7F2"
TEXT, TEXT_2, MUTED, FAINT = "#1C2340", "#3A4160", "#5E6680", "#A0A6B8"
ACCENT, BLUE, PURPLE = "#4F5BD5", "#2F5BEA", "#6C47E6"
PANEL, PANEL_2, HEAD_BG, LINE = "#EEF0FB", "#E2E5F8", "#F6F7FB", "#E6E8F1"
PILL = {False: ("#E2F5E8", "#1E8A47"), True: ("#FDE7EA", "#D6334A")}   # is_ai -> (zemin, yazı)
MODEL_COLORS = {"klasik": "#2EA55A", "cnn_resnet18": "#3B8CF0", "cnn_vgg16": "#F2862E"}
FALLBACK_COLORS = ["#14B8A6", "#E8504A", "#A855F7", "#EAB308"]
ENSEMBLE = "Ortalama (ensemble)"
SS = 3  # şekillerde kenar yumuşatma için süper örnekleme katsayısı

if any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist):
    matplotlib.rcParams["font.sans-serif"] = ["Segoe UI"] + matplotlib.rcParams["font.sans-serif"]


def _load_metrics(key):
    path = config.RESULTS_DIR / f"{key}_metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _model_color(key, i):
    for prefix, color in MODEL_COLORS.items():
        if key.startswith(prefix):
            return color
    return FALLBACK_COLORS[i % len(FALLBACK_COLORS)]


# --- çizim yardımcıları ----------------------------------------------------------------
_FONT_FILES = {"regular": ["segoeui.ttf"], "semibold": ["seguisb.ttf", "segoeuib.ttf"],
               "bold": ["segoeuib.ttf"]}


@lru_cache(maxsize=None)
def _font(weight: str, px: int):
    for name in _FONT_FILES[weight]:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), px)
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return ImageFont.truetype(str(ttf / ("DejaVuSans.ttf" if weight == "regular"
                                         else "DejaVuSans-Bold.ttf")), px)


@lru_cache(maxsize=256)
def _circle(r: int):
    big = Image.new("L", (2 * r * SS, 2 * r * SS), 0)
    ImageDraw.Draw(big).ellipse((0, 0, 2 * r * SS - 1, 2 * r * SS - 1), fill=255)
    return big.resize((2 * r, 2 * r), Image.Resampling.LANCZOS)


def rounded_mask(w, h, r, corners=(1, 1, 1, 1)):
    """Kenarları yumuşatılmış yuvarlak dikdörtgen maskesi. corners: (sol-üst, sağ-üst, sağ-alt, sol-alt)."""
    r = int(max(0, min(r, w // 2, h // 2)))
    mask = Image.new("L", (w, h), 255)
    if r == 0:
        return mask
    c = _circle(r)
    quads = [((0, 0), (0, 0, r, r)), ((w - r, 0), (r, 0, 2 * r, r)),
             ((w - r, h - r), (r, r, 2 * r, 2 * r)), ((0, h - r), (0, r, r, 2 * r))]
    for on, (pos, box) in zip(corners, quads):
        if on:
            mask.paste(c.crop(box), pos)
    return mask


def fill_round(img, box, r, fill, border=None, corners=(1, 1, 1, 1), alpha=1.0):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 2 or h <= 2:
        return
    if border:
        img.paste(Image.new("RGB", (w, h), border), (x0, y0), rounded_mask(w, h, r, corners))
        x0, y0, w, h, r = x0 + 1, y0 + 1, w - 2, h - 2, r - 1
    mask = rounded_mask(w, h, r, corners)
    if alpha < 1:
        mask = mask.point(lambda v: int(v * alpha))
    img.paste(Image.new("RGB", (w, h), fill), (x0, y0), mask)


def drop_shadow(img, box, r, u):
    x0, y0, x1, y1 = (int(v) for v in box)
    pad = int(22 * u)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    m = Image.new("L", (w, h), 0)
    m.paste(rounded_mask(x1 - x0, y1 - y0, r), (pad, pad + int(5 * u)))
    k = 4  # bulanıklaştırmayı küçük boyutta yap (hızlı)
    small = m.resize((max(1, w // k), max(1, h // k)), Image.Resampling.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(12 * u / k))
    m = small.resize((w, h), Image.Resampling.BILINEAR).point(lambda v: int(v * 0.11))
    img.paste(Image.new("RGB", (w, h), (70, 80, 150)), (x0 - pad, y0 - pad), m)


def card(img, box, u):
    drop_shadow(img, box, int(18 * u), u)
    fill_round(img, box, int(18 * u), CARD, border=CARD_BORDER)


def icon(kind, size, color):
    """Basit vektör simgeler (kenarları yumuşatılmış)."""
    size = int(size)
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(1, int(S * 0.09))

    def P(x, y):
        return (x * S, y * S)

    if kind == "trend":
        d.line([P(.08, .80), P(.36, .50), P(.58, .66), P(.86, .30)], fill=color,
               width=int(S * .13), joint="curve")
        d.polygon([P(.95, .16), P(.95, .50), P(.62, .20)], fill=color)
        d.line([P(.08, .94), P(.95, .94)], fill=color, width=int(S * .06))
    elif kind == "table":
        d.rounded_rectangle((*P(.08, .12), *P(.92, .88)), radius=S * .12, outline=color, width=lw)
        d.rectangle((*P(.08, .12), *P(.92, .36)), fill=color)
        for y in (.62,):
            d.line([P(.08, y), P(.92, y)], fill=color, width=lw)
        for x in (.38, .65):
            d.line([P(x, .36), P(x, .88)], fill=color, width=lw)
    elif kind == "bars":
        for x, top in ((.10, .52), (.40, .28), (.70, .08)):
            d.rounded_rectangle((*P(x, top), *P(x + .22, .92)), radius=S * .05, fill=color)
    elif kind == "bulb":
        d.ellipse((*P(.24, .20), *P(.76, .72)), fill=(255, 214, 102))
        d.ellipse((*P(.24, .20), *P(.76, .72)), outline=color, width=lw)
        d.rounded_rectangle((*P(.37, .70), *P(.63, .90)), radius=S * .04, fill=color)
        for a in (200, 240, 270, 300, 340):
            ca, sa = cos(radians(a)), sin(radians(a))
            d.line([(S * (.5 + .36 * ca), S * (.46 + .36 * sa)),
                    (S * (.5 + .48 * ca), S * (.46 + .48 * sa))], fill=color, width=lw)
    elif kind == "check":
        d.ellipse((0, 0, S - 1, S - 1), fill=color)
        d.line([P(.28, .52), P(.44, .67), P(.73, .36)], fill="white", width=int(S * .09),
               joint="curve")
    elif kind == "image":
        d.rounded_rectangle((*P(.06, .14), *P(.94, .86)), radius=S * .12, outline=color, width=lw)
        d.ellipse((*P(.60, .28), *P(.76, .44)), fill=color)
        d.polygon([P(.14, .78), P(.40, .46), P(.60, .70), P(.70, .58), P(.86, .78)], fill=color)
    elif kind == "refresh":
        bbox = (*P(.14, .14), *P(.86, .86))
        d.arc(bbox, start=30, end=300, fill=color, width=int(S * .11))
        a = radians(300)
        cx = cy = S * .5
        R = S * .36
        ex, ey = cx + R * cos(a), cy + R * sin(a)
        tx, ty = -sin(a), cos(a)        # yay yönündeki teğet
        nx, ny = cos(a), sin(a)
        d.polygon([(ex + tx * S * .20, ey + ty * S * .20), (ex + nx * S * .15, ey + ny * S * .15),
                   (ex - nx * S * .15, ey - ny * S * .15)], fill=color)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def paste_icon(img, kind, x, y, size, color):
    ic = icon(kind, size, color)
    img.paste(ic, (int(x), int(y)), ic)


def wrap(text, font, width):
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if font.getlength(cand) <= width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render_chart(w, h, u, rows):
    """rows: [(ad, renk, olasılık|None, ensemble_mi)] -> yatay çubuk grafik (PIL)."""
    dpi = 96 * u
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="white", layout="constrained")
    ax = fig.add_subplot(111)
    n = len(rows)
    y = [n - 1 - i for i in range(n)]
    has = any(p is not None for _, _, p, _ in rows)
    for yi, (_, color, p, ens) in zip(y, rows):
        if p is None:
            continue
        if ens:
            ax.barh(yi, p, height=0.62, color=PURPLE, hatch="//", edgecolor="#A58BF2", linewidth=0.8)
        else:
            ax.barh(yi, p, height=0.62, color=color)
        if p > 0.88:
            ax.text(p - 0.012, yi, f"{p:.3f}", va="center", ha="right", fontsize=11,
                    fontweight="bold", color="white")
        else:
            ax.text(p + 0.012, yi, f"{p:.3f}", va="center", fontsize=11, fontweight="bold", color=TEXT)
    if not has:
        ax.text(0.5, (n - 1) / 2, "Görsel seçildiğinde sonuçlar burada görünecek",
                ha="center", va="center", fontsize=11, color=FAINT)
    ax.plot([0.5, 0.5], [-0.6, n - 0.5], linestyle=(0, (4, 3)), color="#8A90A6", linewidth=1)
    ax.text(0.5, n - 0.12, "karar eşiği (0.5)", ha="center", va="center", fontsize=10, color=TEXT_2,
            bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.9", fc="#E9EBF9", ec="#DADDF2", lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, n + 0.15)
    ax.set_xticks([0, .2, .4, .6, .8, 1.0])
    ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=10.5, color=TEXT)
    ax.set_xlabel("P(Yapay Zeka)  ←  Gerçek  |  Yapay Zeka  →", fontsize=11, color=TEXT_2, labelpad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#2A3150")
        ax.spines[s].set_linewidth(1.1)
    ax.tick_params(colors="#2A3150", length=4)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    img = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
    img = img.convert("RGB")
    return img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)


# --- uygulama --------------------------------------------------------------------------
class App:
    def __init__(self, root: tk.Tk, initial: str | None = None):
        self.root = root
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        self.predictors, self.metrics = [], {}
        self.image = None          # önizleme için küçültülmüş görsel
        self.image_name = ""
        self.results = None        # [(ad, anahtar, olasılık, ms)]
        self.busy = False
        self.view = "chart"
        self.status = "Modeller yükleniyor..."
        self.hits = []
        self._photo = None
        self._chart_cache = (None, None)
        self._job = None

        u = self.scale
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(1380 * u), int(sw * .92)), min(int(960 * u), int(sh * .88))
        root.title("Yapay Zeka ve Gerçek Görüntü – Model Karşılaştırma")
        root.geometry(f"{w}x{h}")
        root.minsize(min(int(1080 * u), w), min(int(740 * u), h))
        root.configure(bg="#F1F2FA")

        self.canvas = tk.Canvas(root, highlightthickness=0, bd=0, bg="#F1F2FA")
        self.canvas.pack(fill="both", expand=True)
        self._img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", lambda _e: self.schedule_render())
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_motion)

        threading.Thread(target=self._load_models, args=(initial,), daemon=True).start()

    # --- olaylar ---------------------------------------------------------------------
    def _hit(self, x, y):
        for (x0, y0, x1, y1), fn in reversed(self.hits):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return fn
        return None

    def _on_click(self, e):
        fn = self._hit(e.x, e.y)
        if fn:
            fn()

    def _on_motion(self, e):
        self.canvas.config(cursor="hand2" if self._hit(e.x, e.y) else "")

    def _set_view(self, view):
        if self.view != view:
            self.view = view
            self.render()

    def reset(self):
        if self.busy:
            return
        self.image, self.image_name, self.results = None, "", None
        if self.predictors:
            self.status = f"{len(self.predictors)} model hazır"
        self.render()

    # --- model yükleme ---------------------------------------------------------------
    def _load_models(self, initial):
        try:
            predictors = load_predictors()
        except Exception as e:  # noqa: BLE001
            msg = f"Modeller yüklenemedi:\n{e}"
            self.root.after(0, lambda: self._error(msg))
            return
        self.root.after(0, lambda: self._models_ready(predictors, initial))

    def _models_ready(self, predictors, initial):
        if not predictors:
            self._error("Eğitilmiş model bulunamadı.\nÖnce `python main.py classic` ve "
                        "`python main.py cnn` çalıştırın.")
            return
        self.predictors = predictors
        self.metrics = {key: _load_metrics(key) for _, key, _ in predictors}
        self.status = f"{len(predictors)} model hazır"
        self.render()
        if initial:
            self.evaluate(initial)

    # --- görsel seçme ve değerlendirme -----------------------------------------------
    def choose(self):
        if self.busy or not self.predictors:
            return
        exts = " ".join(f"*{e}" for e in sorted(IMG_EXT))
        path = filedialog.askopenfilename(
            title="Değerlendirilecek görseli seçin",
            filetypes=[("Görseller", exts), ("Tüm dosyalar", "*.*")])
        if path:
            self.evaluate(path)

    def evaluate(self, source: str):
        if self.busy or not self.predictors:
            return
        self.busy = True
        self.status = "Değerlendiriliyor..."
        self.render()
        threading.Thread(target=self._run, args=(Path(source),), daemon=True).start()

    def _run(self, path: Path):
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Dosya bulunamadı:\n{path}")
            original = load_rgb(path)
        except Exception as e:  # noqa: BLE001
            msg = str(e) if isinstance(e, FileNotFoundError) else \
                f"Görsel açılamadı (geçerli bir görsel dosyası değil):\n{path}\n\n{e}"
            self.root.after(0, lambda: self._error(msg))
            return
        preview = original.copy()
        preview.thumbnail((1600, 1600))
        self.root.after(0, lambda: self._set_image(preview, path.name))

        img = resize_center_crop(original)  # eğitimdeki ön işlemle aynı
        results = []
        try:
            for name, key, fn in self.predictors:
                t0 = time.perf_counter()
                p = fn(img)
                results.append((name, key, p, (time.perf_counter() - t0) * 1000))
        except Exception as e:  # noqa: BLE001
            msg = f"Tahmin sırasında hata:\n{e}"
            self.root.after(0, lambda: self._error(msg))
            return
        self.root.after(0, lambda: self._done(results))

    def _set_image(self, preview, name):
        self.image, self.image_name, self.results = preview, name, None
        self.render()

    def _done(self, results):
        self.busy = False
        self.results = results
        self.status = f"Tamamlandı · {self.image_name}"
        self.render()

    def _error(self, msg):
        self.busy = False
        self.status = "Hata – başka bir görsel seçin"
        self.render()
        messagebox.showerror("Hata", msg)

    # --- çizim -----------------------------------------------------------------------
    def schedule_render(self):
        if self._job:
            self.root.after_cancel(self._job)
        self._job = self.root.after(50, self.render)

    def _rows(self):
        """Model satırları: (ad, anahtar, renk, olasılık|None, ms|None)."""
        res = {k: (p, ms) for _, k, p, ms in (self.results or [])}
        rows = []
        for i, (name, key, _) in enumerate(self.predictors):
            p, ms = res.get(key, (None, None))
            rows.append((name, key, _model_color(key, i), p, ms))
        return rows

    def render(self):
        self._job = None
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        if W < 200 or H < 200:
            return
        u = self.scale
        grad = np.linspace(0, 1, H)[:, None, None]
        bg = (np.array(BG_TOP) * (1 - grad) + np.array(BG_BOTTOM) * grad).astype(np.uint8)
        img = Image.fromarray(np.repeat(bg, W, axis=1), "RGB")
        self.hits = []

        m = int(24 * u)
        self._draw_header(img, W, u, m)
        top, bottom = int(116 * u), H - m
        lw = int(min(max(W * 0.29, 330 * u), 430 * u))
        self._draw_left(img, m, top, m + lw, bottom, u)
        rx0, rx1 = m + lw + int(22 * u), W - m
        n_rows = (len(self.predictors) + 1) if self.predictors else 4
        table_h = int((66 + 44 + 44 * n_rows + 14) * u)
        self._draw_table_card(img, (rx0, top, rx1, top + table_h), u)
        self._draw_chart_card(img, (rx0, top + table_h + int(20 * u), rx1, bottom), u)

        self._photo = ImageTk.PhotoImage(img)
        self.canvas.itemconfig(self._img_item, image=self._photo)

    def _draw_header(self, img, W, u, m):
        d = ImageDraw.Draw(img)
        paste_icon(img, "trend", m + 6 * u, 30 * u, 44 * u, ACCENT)
        d.text((m + 68 * u, 52 * u), "Yapay Zeka ve Gerçek Görüntü", font=_font("bold", int(24 * u)),
               fill=TEXT, anchor="lm")
        bw, bh = 122 * u, 46 * u
        bx0, by0 = W - m - bw, 28 * u
        drop_shadow(img, (bx0, by0, bx0 + bw, by0 + bh), int(bh / 2), u * 0.5)
        fill_round(img, (bx0, by0, bx0 + bw, by0 + bh), int(bh / 2), CARD, border=CARD_BORDER)
        paste_icon(img, "refresh", bx0 + 22 * u, by0 + bh / 2 - 10 * u, 20 * u, TEXT)
        d.text((bx0 + 52 * u, by0 + bh / 2), "Yenile", font=_font("semibold", int(16 * u)),
               fill=TEXT, anchor="lm")
        self.hits.append(((bx0, by0, bx0 + bw, by0 + bh), self.reset))
        d.text((bx0 - 18 * u, by0 + bh / 2), self.status, font=_font("regular", int(13.5 * u)),
               fill=MUTED, anchor="rm")

    def _draw_left(self, img, x0, y0, x1, bottom, u):
        d = ImageDraw.Draw(img)
        panel_h = int(292 * u)
        img_h = int(max(170 * u, min((x1 - x0) * 0.80, bottom - y0 - panel_h - 32 * u)))
        y1 = min(bottom, y0 + img_h + panel_h + int(32 * u))
        card(img, (x0, y0, x1, y1), u)
        r = int(18 * u)

        # görsel alanı
        ix0, iy0, ix1, iy1 = x0 + 1, y0 + 1, x1 - 1, y0 + img_h
        iw, ih = ix1 - ix0, iy1 - iy0
        if self.image is not None:
            fitted = ImageOps.fit(self.image, (iw, ih), method=Image.Resampling.LANCZOS)
            img.paste(fitted, (ix0, iy0), rounded_mask(iw, ih, r, (1, 1, 0, 0)))
        else:
            fill_round(img, (ix0, iy0, ix1, iy1), r, PANEL, corners=(1, 1, 0, 0))
            cx, cy = (ix0 + ix1) / 2, (iy0 + iy1) / 2
            paste_icon(img, "image", cx - 30 * u, cy - 62 * u, 60 * u, "#8E96D8")
            d.text((cx, cy + 20 * u), "Görsel seçmek için tıklayın", font=_font("semibold", int(16 * u)),
                   fill=TEXT, anchor="mm")
            d.text((cx, cy + 46 * u), "JPG, PNG, WEBP, BMP, GIF, TIFF", font=_font("regular", int(13 * u)),
                   fill=MUTED, anchor="mm")
        if self.busy:
            fill_round(img, (ix0, iy0, ix1, iy1), r, "#141828", corners=(1, 1, 0, 0), alpha=0.55)
            d.text(((ix0 + ix1) / 2, (iy0 + iy1) / 2), "Değerlendiriliyor...",
                   font=_font("semibold", int(18 * u)), fill="white", anchor="mm")
        else:
            self.hits.append(((ix0, iy0, ix1, iy1), self.choose))

        # "Görsel Seç" düğmesi (görselin sağ üstünde)
        f = _font("semibold", int(14.5 * u))
        label = "Görsel Seç"
        ph = 38 * u
        pw = 14 * u + 18 * u + 8 * u + f.getlength(label) + 16 * u
        px1, py0 = ix1 - 14 * u, iy0 + 14 * u
        px0 = px1 - pw
        fill_round(img, (px0, py0, px1, py0 + ph), int(ph / 2), "#1C2034", alpha=0.85)
        paste_icon(img, "image", px0 + 14 * u, py0 + ph / 2 - 9 * u, 18 * u, "white")
        d.text((px0 + 40 * u, py0 + ph / 2), label, font=f, fill="white", anchor="lm")
        if not self.busy:
            self.hits.append(((px0, py0, px1, py0 + ph), self.choose))

        # sonuç paneli
        qx0, qy0, qx1, qy1 = x0 + 16 * u, iy1 + 16 * u, x1 - 16 * u, y1 - 16 * u
        fill_round(img, (qx0, qy0, qx1, qy1), int(16 * u), PANEL)
        paste_icon(img, "bulb", qx0 + 20 * u, qy0 + 20 * u, 28 * u, ACCENT)
        d.text((qx0 + 56 * u, qy0 + 35 * u), "Sonuç", font=_font("semibold", int(17 * u)),
               fill=ACCENT, anchor="lm")

        rows = self._rows()
        probs = [p for *_, p, _ in rows if p is not None]
        if probs:
            avg = sum(probs) / len(probs)
            verdict = config.CLASS_NAMES[int(avg >= 0.5)]
            votes_ai, n = sum(p >= 0.5 for p in probs), len(probs)
            if votes_ai in (0, n):
                desc = f"Tüm modeller ({n}/{n}) hemfikir: '{verdict}'."
            else:
                desc = (f"Modeller ayrışıyor: {votes_ai} model 'Yapay Zeka', "
                        f"{n - votes_ai} model 'Gerçek' diyor.")
            avg_txt = f"{avg:.3f}"
        else:
            verdict, avg_txt = "—", "—"
            desc = ("Değerlendiriliyor..." if self.busy
                    else "Değerlendirmek için bir görsel seçin.")
        d.text((qx0 + 22 * u, qy0 + 84 * u), verdict, font=_font("bold", int(32 * u)), fill=TEXT,
               anchor="lm")
        fd = _font("regular", int(15 * u))
        for i, line in enumerate(wrap(desc, fd, qx1 - qx0 - 44 * u)[:3]):
            d.text((qx0 + 22 * u, qy0 + (126 + 23 * i) * u), line, font=fd, fill=TEXT_2, anchor="lm")

        bx0, by1 = qx0 + 14 * u, qy1 - 14 * u
        by0, bx1 = by1 - 84 * u, qx1 - 14 * u
        if by0 > qy0 + 150 * u:
            fill_round(img, (bx0, by0, bx1, by1), int(16 * u), PANEL_2)
            cy = (by0 + by1) / 2
            paste_icon(img, "check", bx0 + 18 * u, cy - 23 * u, 46 * u, PURPLE)
            d.text((bx0 + 80 * u, cy - 14 * u), "Ortalama P(yapay zeka) =",
                   font=_font("regular", int(15 * u)), fill=TEXT_2, anchor="lm")
            d.text((bx0 + 80 * u, cy + 15 * u), avg_txt, font=_font("bold", int(25 * u)),
                   fill=TEXT, anchor="lm")

    def _card_title(self, img, box, u, kind, title):
        x0, y0 = box[0], box[1]
        d = ImageDraw.Draw(img)
        paste_icon(img, kind, x0 + 24 * u, y0 + 21 * u, 28 * u, BLUE)
        d.text((x0 + 64 * u, y0 + 35 * u), title, font=_font("semibold", int(18.5 * u)), fill=TEXT,
               anchor="lm")

    def _draw_table_card(self, img, box, u):
        x0, y0, x1, y1 = box
        card(img, box, u)
        self._card_title(img, box, u, "table", "Model Karşılaştırma Özeti")
        d = ImageDraw.Draw(img)
        if self.predictors:
            f = _font("regular", int(12.5 * u))
            badge = f"{len(self.predictors)} Model • 6 Metrik"
            bw = f.getlength(badge) + 24 * u
            fill_round(img, (x1 - 20 * u - bw, y0 + 21 * u, x1 - 20 * u, y0 + 49 * u), int(14 * u), "#F1F2F8")
            d.text((x1 - 20 * u - bw / 2, y0 + 35 * u), badge, font=f, fill=MUTED, anchor="mm")

        cols = [("Model", 2.3, "model"), ("P(Yapay Zeka)", 1.2, "c"), ("Tahmin", 1.25, "c"),
                ("Güven", 0.9, "c"), ("Süre (ms)", 0.95, "c"), ("Test Doğruluk", 1.2, "c"),
                ("Test ROC-AUC", 1.2, "c")]
        rows = []
        model_rows = self._rows()
        for name, key, color, p, ms in model_rows:
            m = self.metrics.get(key, {})
            rows.append(([("model", name, color, False),
                          ("text", f"{p:.3f}" if p is not None else None, False),
                          ("pill", p >= 0.5 if p is not None else None),
                          ("text", f"%{100 * max(p, 1 - p):.1f}" if p is not None else None, False),
                          ("text", f"{ms:.0f}" if ms is not None else None, False),
                          ("text", f"{m['accuracy']:.3f}" if "accuracy" in m else None, False),
                          ("text", f"{m['roc_auc']:.3f}" if "roc_auc" in m else None, False)], False))
        if model_rows:
            probs = [r[3] for r in model_rows if r[3] is not None]
            avg = sum(probs) / len(probs) if probs else None
            rows.append(([("model", ENSEMBLE, PURPLE, True),
                          ("text", f"{avg:.3f}" if avg is not None else None, True),
                          ("pill", avg >= 0.5 if avg is not None else None),
                          ("text", f"%{100 * max(avg, 1 - avg):.1f}" if avg is not None else None, False),
                          ("text", None, False), ("text", None, False), ("text", None, False)], True))
        self._draw_table(img, (x0 + 12 * u, y0 + 66 * u, x1 - 12 * u), cols, rows, u,
                         empty="Modeller yükleniyor...")

    def _draw_table(self, img, box, cols, rows, u, empty=""):
        x0, y0, x1 = box
        d = ImageDraw.Draw(img)
        hh, rh = 44 * u, 44 * u
        y1 = y0 + hh + rh * max(len(rows), 1)
        r = int(10 * u)
        fill_round(img, (x0, y0, x1, y1), r, "#FFFFFF", border=LINE)
        fill_round(img, (x0 + 1, y0 + 1, x1 - 1, y0 + hh), r - 1, HEAD_BG, corners=(1, 1, 0, 0))
        if rows and rows[-1][1]:
            fill_round(img, (x0 + 1, y1 - rh, x1 - 1, y1 - 1), r - 1, PANEL, corners=(0, 0, 1, 1))

        total = sum(w for _, w, _ in cols)
        xs = [x0]
        for _, w, _ in cols:
            xs.append(xs[-1] + (x1 - x0) * w / total)
        for x in xs[1:-1]:
            d.line([(x, y0 + 1), (x, y1 - 1)], fill=LINE, width=max(1, int(u)))
        for i in range(len(rows) + 1):
            y = y0 + hh + rh * i
            if y < y1 - 1:
                d.line([(x0 + 1, y), (x1 - 1, y)], fill=LINE, width=max(1, int(u)))

        for (title, _, _), a, b in zip(cols, xs, xs[1:]):
            size = 14 * u  # dar sütunda başlığı sığacak kadar küçült
            while size > 10 * u and _font("semibold", int(size)).getlength(title) > b - a - 12 * u:
                size -= 0.5 * u
            d.text(((a + b) / 2, y0 + hh / 2), title, font=_font("semibold", int(size)),
                   fill=TEXT_2, anchor="mm")
        if not rows:
            d.text(((x0 + x1) / 2, y0 + hh + rh / 2), empty, font=_font("regular", int(14 * u)),
                   fill=FAINT, anchor="mm")
            return y1

        for i, (cells, _) in enumerate(rows):
            cy = y0 + hh + rh * i + rh / 2
            for cell, a, b in zip(cells, xs, xs[1:]):
                cx = (a + b) / 2
                kind = cell[0]
                if kind == "model":
                    _, name, color, bold = cell
                    dr = int(5 * u)
                    fill_round(img, (a + 16 * u, cy - dr, a + 16 * u + 2 * dr, cy + dr), dr, color)
                    weight, size = ("bold" if bold else "regular"), 15 * u
                    while size > 12 * u and _font(weight, int(size)).getlength(name) > b - a - 44 * u:
                        size -= 0.5 * u  # önce yazıyı küçült, yetmezse kısalt
                    f = _font(weight, int(size))
                    label = name
                    while f.getlength(label) > b - a - 44 * u and len(label) > 4:
                        label = label[:-2] + "…"
                    d.text((a + 36 * u, cy), label, font=f, fill=TEXT, anchor="lm")
                elif kind == "pill":
                    is_ai = cell[1]
                    if is_ai is None:
                        d.text((cx, cy), "—", font=_font("regular", int(15 * u)), fill=FAINT, anchor="mm")
                        continue
                    label = config.CLASS_NAMES[int(is_ai)]
                    bgc, fgc = PILL[is_ai]
                    f = _font("semibold", int(14 * u))
                    pw, ph = f.getlength(label) + 22 * u, 28 * u
                    fill_round(img, (cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2), int(8 * u), bgc)
                    d.text((cx, cy), label, font=f, fill=fgc, anchor="mm")
                else:
                    _, s, bold = cell
                    if s is None:
                        d.text((cx, cy), "—", font=_font("regular", int(15 * u)), fill=FAINT, anchor="mm")
                    else:
                        d.text((cx, cy), s, font=_font("bold" if bold else "regular", int(15 * u)),
                               fill=TEXT, anchor="mm")
        return y1

    def _draw_toggle(self, img, x1, y, u):
        d = ImageDraw.Draw(img)
        f = _font("semibold", int(15 * u))
        h = 40 * u
        x = x1
        for view, label, kind in (("table", "Tablo", "table"), ("chart", "Grafik", "bars")):
            w = 16 * u + 18 * u + 8 * u + f.getlength(label) + 18 * u
            box = (x - w, y, x, y + h)
            active = self.view == view
            fill_round(img, box, int(h / 2), BLUE if active else CARD, border=None if active else CARD_BORDER)
            fg = "white" if active else TEXT
            paste_icon(img, kind, x - w + 16 * u, y + h / 2 - 9 * u, 18 * u, fg)
            d.text((x - w + 42 * u, y + h / 2), label, font=f, fill=fg, anchor="lm")
            self.hits.append((box, lambda v=view: self._set_view(v)))
            x -= w + 8 * u

    def _draw_chart_card(self, img, box, u):
        x0, y0, x1, y1 = box
        if y1 - y0 < 160 * u:
            return
        card(img, box, u)
        self._card_title(img, box, u, "bars", "Modellerin Tahmin Karşılaştırması")
        self._draw_toggle(img, x1 - 20 * u, y0 + 15 * u, u)
        cx0, cy0, cx1, cy1 = int(x0 + 16 * u), int(y0 + 70 * u), int(x1 - 16 * u), int(y1 - 12 * u)

        model_rows = self._rows()
        probs = [p for *_, p, _ in model_rows if p is not None]
        avg = sum(probs) / len(probs) if probs else None
        if self.view == "chart":
            rows = [(name, color, p, False) for name, _, color, p, _ in model_rows]
            if rows:
                rows.append((ENSEMBLE, PURPLE, avg, True))
            key = (cx1 - cx0, cy1 - cy0, tuple(rows))
            if self._chart_cache[0] != key:
                chart = render_chart(cx1 - cx0, cy1 - cy0, u, rows) if rows else \
                    Image.new("RGB", (cx1 - cx0, cy1 - cy0), "white")
                self._chart_cache = (key, chart)
            img.paste(self._chart_cache[1], (cx0, cy0))
        else:
            cols = [("Model", 2.0, "model"), ("P(Gerçek)", 1.2, "c"), ("P(Yapay Zeka)", 1.3, "c"),
                    ("Tahmin", 1.2, "c"), ("Eşiğe uzaklık", 1.3, "c")]

            def row(name, color, p, ens):
                return ([("model", name, color, ens),
                         ("text", f"{1 - p:.3f}" if p is not None else None, ens),
                         ("text", f"{p:.3f}" if p is not None else None, ens),
                         ("pill", p >= 0.5 if p is not None else None),
                         ("text", f"{abs(p - 0.5):.3f}" if p is not None else None, False)], ens)
            rows = [row(name, color, p, False) for name, _, color, p, _ in model_rows]
            if rows:
                rows.append(row(ENSEMBLE, PURPLE, avg, True))
            ty1 = self._draw_table(img, (cx0 + 4 * u, cy0 + 6 * u, cx1 - 4 * u), cols, rows, u,
                                   empty="Modeller yükleniyor...")
            if not probs and rows:
                ImageDraw.Draw(img).text(((cx0 + cx1) / 2, ty1 + 30 * u),
                                         "Görsel seçildiğinde sonuçlar burada görünecek",
                                         font=_font("regular", int(14 * u)), fill=FAINT, anchor="mm")


def _enable_dpi_awareness():
    """Windows'ta yüksek DPI ekranlarda bulanık görüntüyü önler."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 (Windows dışı veya eski sürüm)
        pass


def run_gui(initial: str | None = None):
    _enable_dpi_awareness()
    root = tk.Tk()
    App(root, initial)
    root.mainloop()
