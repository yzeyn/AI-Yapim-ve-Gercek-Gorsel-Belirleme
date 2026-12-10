"""Masaüstü arayüzü: "Görsel Seç" ile bilgisayardan bir görsel seçilir, eğitilmiş tüm modellerle
değerlendirilir ve sonuçlar tablo + grafik olarak karşılaştırmalı gösterilir."""
import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("Agg")  # grafik resim olarak çizilip pencereye konur (ekran ölçeğinden bağımsız)
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from . import config  # noqa: E402
from .data import load_rgb, resize_center_crop  # noqa: E402
from .predict import IMG_EXT, load_predictors  # noqa: E402

COLOR_AI = "#d9534f"
COLOR_REAL = "#2e8b57"
PREVIEW_SIZE = 360  # 96 DPI'da piksel; ekran ölçeğine göre büyütülür


def _load_metrics(key):
    path = config.RESULTS_DIR / f"{key}_metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _open_image(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı:\n{path}")
    return load_rgb(path)


class App:
    def __init__(self, root: tk.Tk, initial: str | None = None):
        self.root = root
        self.predictors = []
        self.metrics = {}
        self._photo = None
        self._chart_photo = None
        self._last = None          # son sonuçlar (grafik yeniden çizimi için)
        self._redraw_job = None
        self._busy = False
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        self.preview_px = int(PREVIEW_SIZE * self.scale)
        px = self.preview_px

        root.title("Yapay Zeka vs Gerçek Görüntü – Model Karşılaştırma")
        root.geometry(f"{int(1180 * self.scale)}x{int(740 * self.scale)}")
        root.minsize(int(980 * self.scale), int(620 * self.scale))

        # Üst: görsel seçme düğmesi ve durum
        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        self.btn = ttk.Button(top, text="Görsel Seç...", command=self.choose, state="disabled")
        self.btn.pack(side="left")
        self.status = tk.StringVar(value="Modeller yükleniyor...")
        ttk.Label(top, textvariable=self.status, foreground="#555555").pack(side="left", padx=12)

        body = ttk.Frame(root, padding=(10, 0, 10, 10))
        body.pack(fill="both", expand=True)

        # Sol: görsel önizleme ve genel karar
        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=(0, 12))
        preview_box = tk.Frame(left, width=px, height=px, bg="#eeeeee")
        preview_box.pack()
        preview_box.pack_propagate(False)
        self.preview = tk.Label(preview_box, bg="#eeeeee", text="Görsel seçilmedi", fg="#777777")
        self.preview.pack(fill="both", expand=True)
        self.file_label = ttk.Label(left, text="", wraplength=px, foreground="#555555")
        self.file_label.pack(pady=(6, 0), anchor="w")
        self.verdict = tk.Label(left, text="", font=("Segoe UI", 16, "bold"))
        self.verdict.pack(pady=(14, 0), anchor="w")
        self.agreement = ttk.Label(left, text="", wraplength=px)
        self.agreement.pack(pady=(4, 0), anchor="w")

        # Sağ: tablo ve grafik
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        cols = ("model", "prob", "pred", "conf", "time", "acc", "auc")
        heads = ("Model", "P(Yapay Zeka)", "Tahmin", "Güven", "Süre (ms)",
                 "Test Doğruluk", "Test ROC-AUC")
        widths = (170, 105, 100, 70, 80, 100, 100)
        self.table = ttk.Treeview(right, columns=cols, show="headings", height=5)
        for c, h, w in zip(cols, heads, widths):
            self.table.heading(c, text=h)
            self.table.column(c, width=int(w * self.scale), anchor="w" if c == "model" else "center")
        self.table.tag_configure("ai", foreground=COLOR_AI)
        self.table.tag_configure("real", foreground=COLOR_REAL)
        self.table.tag_configure("ens", font=("Segoe UI", 9, "bold"))
        ttk.Style(root).configure("Treeview", rowheight=int(22 * self.scale))
        self.table.pack(fill="x")

        # Grafik: Agg ile tam piksel boyutunda çizilip Label içinde gösterilir
        self.chart = tk.Label(right, bg="white", bd=0)
        self.chart.pack(fill="both", expand=True, pady=(10, 0))
        self.chart.bind("<Configure>", lambda _e: self._schedule_redraw())

        threading.Thread(target=self._load_models, args=(initial,), daemon=True).start()

    # --- model yükleme ---------------------------------------------------------------
    def _load_models(self, initial):
        try:
            predictors = load_predictors()
        except Exception as e:  # noqa: BLE001
            msg = f"Modeller yüklenemedi:\n{e}"
            self.root.after(0, lambda: self._fatal(msg))
            return
        self.root.after(0, lambda: self._models_ready(predictors, initial))

    def _models_ready(self, predictors, initial):
        if not predictors:
            self._fatal("Eğitilmiş model bulunamadı.\nÖnce `python main.py classic` ve "
                        "`python main.py cnn` çalıştırın.")
            return
        self.predictors = predictors
        self.metrics = {key: _load_metrics(key) for _, key, _ in predictors}
        self._set_busy(False)
        self.status.set(f"{len(predictors)} model hazır: " + ", ".join(n for n, _, _ in predictors))
        if initial:
            self.evaluate(initial)

    def _fatal(self, msg):
        self.status.set("Hata")
        messagebox.showerror("Hata", msg)

    def _set_busy(self, busy: bool):
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.btn.config(state=state)

    # --- görsel alma ve değerlendirme -------------------------------------------------
    def choose(self):
        exts = " ".join(f"*{e}" for e in sorted(IMG_EXT))
        path = filedialog.askopenfilename(
            title="Değerlendirilecek görseli seçin",
            filetypes=[("Görseller", exts), ("Tüm dosyalar", "*.*")])
        if path:
            self.evaluate(path)

    def evaluate(self, source: str):
        if self._busy or not self.predictors:
            return
        self._set_busy(True)
        self.status.set("Değerlendiriliyor...")
        threading.Thread(target=self._run, args=(Path(source),), daemon=True).start()

    def _run(self, path: Path):
        try:
            original = _open_image(path)
        except Exception as e:  # noqa: BLE001
            msg = str(e) if isinstance(e, FileNotFoundError) else \
                f"Görsel açılamadı (geçerli bir görsel dosyası değil):\n{path}\n\n{e}"
            self.root.after(0, lambda: self._done_error(msg))
            return
        self.root.after(0, lambda: self._show_preview(original, path.name))

        img = resize_center_crop(original)  # eğitimdeki ön işlemle aynı
        results = []
        try:
            for mname, key, fn in self.predictors:
                t0 = time.perf_counter()
                p = fn(img)
                results.append((mname, key, p, (time.perf_counter() - t0) * 1000))
        except Exception as e:  # noqa: BLE001
            msg = f"Tahmin sırasında hata:\n{e}"
            self.root.after(0, lambda: self._done_error(msg))
            return
        self.root.after(0, lambda: self._show(results))

    def _done_error(self, msg):
        self._set_busy(False)
        self.status.set("Hata – başka bir görsel seçin.")
        messagebox.showerror("Hata", msg)

    # --- sonuçları gösterme -----------------------------------------------------------
    def _show_preview(self, original, name):
        r = self.preview_px / max(original.size)  # küçük görselleri de kutuya sığdır
        thumb = original.resize((max(1, round(original.width * r)), max(1, round(original.height * r))),
                                Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(thumb)
        self.preview.config(image=self._photo, text="")
        self.file_label.config(text=f"{name}  ({original.width}×{original.height})")
        self.verdict.config(text="")
        self.agreement.config(text="")
        self.status.set("Değerlendiriliyor...")

    def _show(self, results):
        self._set_busy(False)
        self.status.set("Tamamlandı. Yeni bir görsel seçebilirsiniz.")

        self.table.delete(*self.table.get_children())
        for name, key, p, ms in results:
            m = self.metrics.get(key, {})
            is_ai = p >= 0.5
            self.table.insert("", "end", tags=("ai" if is_ai else "real",), values=(
                name, f"{p:.3f}", config.CLASS_NAMES[int(is_ai)],
                f"%{100 * max(p, 1 - p):.1f}", f"{ms:.0f}",
                f"{m['accuracy']:.3f}" if "accuracy" in m else "-",
                f"{m['roc_auc']:.3f}" if "roc_auc" in m else "-"))

        probs = [p for _, _, p, _ in results]
        avg = sum(probs) / len(probs)
        avg_ai = avg >= 0.5
        if len(results) > 1:
            self.table.insert("", "end", tags=("ens", "ai" if avg_ai else "real"), values=(
                "Ortalama (ensemble)", f"{avg:.3f}", config.CLASS_NAMES[int(avg_ai)],
                f"%{100 * max(avg, 1 - avg):.1f}", "", "", ""))

        self.verdict.config(text=f"Sonuç: {config.CLASS_NAMES[int(avg_ai)]}",
                            fg=COLOR_AI if avg_ai else COLOR_REAL)
        votes_ai = sum(p >= 0.5 for p in probs)
        n = len(probs)
        if votes_ai in (0, n):
            text = f"Tüm modeller ({n}/{n}) hemfikir."
        else:
            text = (f"Modeller ayrışıyor: {votes_ai} model 'Yapay Zeka', "
                    f"{n - votes_ai} model 'Gerçek' diyor.")
        self.agreement.config(text=text + f"\nOrtalama P(yapay zeka) = {avg:.3f}")

        self._last = (results, avg)
        self._redraw_chart()

    # --- grafik -----------------------------------------------------------------------
    def _schedule_redraw(self):
        if self._redraw_job:
            self.root.after_cancel(self._redraw_job)
        self._redraw_job = self.root.after(80, self._redraw_chart)

    def _redraw_chart(self):
        self._redraw_job = None
        w, h = self.chart.winfo_width(), self.chart.winfo_height()
        if w < 50 or h < 50:
            return
        dpi = 96 * self.scale  # yazı boyutları ekran ölçeğiyle büyür
        fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi, layout="constrained")
        ax = fig.add_subplot(111)
        if self._last:
            self._plot(ax, *self._last)
        else:
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("P(Yapay Zeka)")
            ax.set_title("Bir görsel seçin")
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        img = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        self._chart_photo = ImageTk.PhotoImage(img)
        self.chart.config(image=self._chart_photo)

    @staticmethod
    def _plot(ax, results, avg):
        names = [n for n, _, _, _ in results]
        probs = [p for _, _, p, _ in results]
        if len(results) > 1:
            names.append("Ortalama (ensemble)")
            probs.append(avg)
        colors = [COLOR_AI if p >= 0.5 else COLOR_REAL for p in probs]
        y = list(range(len(names)))[::-1]
        bars = ax.barh(y, probs, color=colors, height=0.6)
        if len(results) > 1:
            bars[-1].set_hatch("//")
            bars[-1].set_edgecolor("white")
        for yi, p in zip(y, probs):
            if p > 0.85:  # uzun çubukta etiketi içeri yaz
                ax.text(p - 0.01, yi, f"{p:.3f}", va="center", ha="right", fontsize=10,
                        color="white", fontweight="bold")
            else:
                ax.text(p + 0.01, yi, f"{p:.3f}", va="center", fontsize=10)
        ax.axvline(0.5, color="#444444", linestyle="--", linewidth=1)
        ax.text(0.5, len(names) - 0.4, "karar eşiği (0.5)", ha="center", fontsize=8, color="#444444")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(names) - 0.2)
        ax.set_xlabel("P(Yapay Zeka)   ←  Gerçek  |  Yapay Zeka  →")
        ax.set_title("Modellerin tahmin karşılaştırması")
        ax.spines[["top", "right"]].set_visible(False)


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
