import html
import inspect
import os

import gradio as gr
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import cbam

cbam.register_cbam()  # wajib sebelum memuat model CBAM
model = YOLO("E4_cbam_aug_best.pt")

IOU = 0.7
IMGSZ = 640
DEFAULT_CONF = 0.25

# ---------------------------------------------------------------------------
# Warna kelas. Dipakai sama persis di legenda, kotak deteksi, dan ringkasan,
# jadi mata cukup mengingat satu warna per material.
# Semua warna lolos kontras 4.5:1 dengan teks putih untuk label kotak.
# ---------------------------------------------------------------------------
CLASS_COLORS = {
    "plastic": "#2860D8",
    "paper": "#B45F06",
    "metal": "#5B6B7F",
    "organic": "#1F7A3D",
    "glass": "#0B7D7D",
    "other": "#9A4FD1",
}
FALLBACK_COLORS = ["#C2410C", "#7C3AED", "#BE185D", "#0369A1", "#4D7C0F", "#A16207"]


def color_for(name, idx=0):
    return CLASS_COLORS.get(str(name).lower(), FALLBACK_COLORS[int(idx) % len(FALLBACK_COLORS)])


def hex_to_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# Menggambar kotak deteksi
# ---------------------------------------------------------------------------
def load_font(size):
    for path in (
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_detections(image, dets):
    img = image.convert("RGB").copy()
    w, h = img.size
    scale = max(w, h) / 800
    line = max(2, round(3 * scale))
    font = load_font(max(13, round(15 * scale)))
    pad = max(3, round(4 * scale))
    draw = ImageDraw.Draw(img)

    for d in dets:
        x1, y1, x2, y2 = d["box"]
        rgb = hex_to_rgb(d["color"])
        draw.rounded_rectangle((x1, y1, x2, y2), radius=max(2, line), outline=rgb, width=line)

        text = f"{d['name']} {d['conf']:.2f}"
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
        box_w, box_h = tw + pad * 2, th + pad * 2
        # label di atas kotak; kalau tidak muat, taruh di dalam kotak
        ly = y1 - box_h if y1 - box_h >= 0 else y1
        lx = min(max(0, x1), max(0, w - box_w))
        draw.rectangle((lx, ly, lx + box_w, ly + box_h), fill=rgb)
        draw.text((lx + pad - l, ly + pad - t), text, font=font, fill=(255, 255, 255))
    return img


# ---------------------------------------------------------------------------
# Potongan HTML: header, legenda, ringkasan, status kosong
# ---------------------------------------------------------------------------
def legend_html():
    items = []
    for idx, name in sorted(model.names.items()):
        items.append(
            f'<li><i style="background:{color_for(name, idx)}"></i>{html.escape(str(name))}</li>'
        )
    return "".join(items)


HEADER_HTML = f"""
<header class="hdr">
  <h1>Deteksi Material Sampah</h1>
  <p>Unggah foto sampah. Model menandai setiap objek dan menyebutkan jenis materialnya.</p>
  <ul class="legend" aria-label="Kelas yang dikenali">{legend_html()}</ul>
</header>
"""

EMPTY_HTML = """
<div class="empty">
  <p class="empty-title">Belum ada hasil</p>
  <p>Unggah foto atau ambil gambar lewat kamera. Deteksi berjalan otomatis, dan ringkasan jumlah objek per kelas muncul di sini.</p>
</div>
"""

FOOTER_HTML = """
<footer class="ftr">
  YOLO11s + CBAM + Augmentasi (model E4). Input 640 px, IoU 0.7.
</footer>
"""


def summary_html(dets, conf):
    if not dets:
        return f"""
<div class="empty">
  <p class="empty-title">Tidak ada objek terdeteksi</p>
  <p>Pada confidence minimum {conf:.2f} model belum menemukan objek. Turunkan nilai di slider, atau pakai foto dengan objek lebih besar dan cahaya lebih terang.</p>
</div>
"""
    groups = {}
    for d in dets:
        g = groups.setdefault(d["name"], {"color": d["color"], "n": 0, "best": 0.0})
        g["n"] += 1
        g["best"] = max(g["best"], d["conf"])

    rows = []
    for name, g in sorted(groups.items(), key=lambda kv: (-kv[1]["n"], kv[0])):
        rows.append(
            f'<tr><td><span class="cls"><i style="background:{g["color"]}"></i>{html.escape(str(name))}</span></td>'
            f'<td class="num">{g["n"]}</td><td class="num">{g["best"]:.2f}</td></tr>'
        )

    total = len(dets)
    return f"""
<div class="sum">
  <p class="sum-line"><b>{total} objek</b> terdeteksi pada confidence minimum {conf:.2f}.</p>
  <table>
    <thead><tr><th>Kelas</th><th class="num">Jumlah</th><th class="num">Skor tertinggi</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
"""


# ---------------------------------------------------------------------------
# Inferensi
# ---------------------------------------------------------------------------
def detect(image, conf):
    if image is None:
        gr.Warning("Unggah atau ambil foto dulu.")
        return None, EMPTY_HTML

    try:
        res = model.predict(image, conf=conf, iou=IOU, imgsz=IMGSZ, verbose=False)[0]
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"Deteksi gagal: {exc}")

    names = model.names
    dets = []
    for c, s, xyxy in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
        idx = int(c)
        name = names[idx]
        dets.append({"name": name, "conf": float(s), "box": xyxy, "color": color_for(name, idx)})
    dets.sort(key=lambda d: -d["conf"])

    return draw_detections(image, dets), summary_html(dets, conf)


def redetect(image, conf):
    """Dipanggil saat slider dilepas: jalankan ulang hanya kalau sudah ada foto."""
    if image is None:
        return gr.update(), gr.update()
    return detect(image, conf)


def reset():
    return None, None, EMPTY_HTML


# ---------------------------------------------------------------------------
# Tema dan CSS
# ---------------------------------------------------------------------------
INK = "#17201B"

THEME = gr.themes.Base(
    primary_hue="slate",
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#F6F5F1",
    body_background_fill_dark="#F6F5F1",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#E2E0D8",
    block_border_color_dark="#E2E0D8",
    button_primary_background_fill=INK,
    button_primary_background_fill_dark=INK,
    button_primary_background_fill_hover="#2C3B32",
    button_primary_background_fill_hover_dark="#2C3B32",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_primary_border_color=INK,
    button_primary_border_color_dark=INK,
)

CSS = """
:root, .dark {
  --ink: #17201B;
  --ink-soft: #4A5650;
  --line: #E2E0D8;
  --paper: #F6F5F1;
  --surface: #FFFFFF;
  --body-text-color: #17201B;
  --body-text-color-subdued: #4A5650;
  --block-label-text-color: #4A5650;
  --block-title-text-color: #17201B;
  --block-info-text-color: #4A5650;
  --background-fill-primary: #FFFFFF;
  --background-fill-secondary: #F6F5F1;
  --border-color-primary: #E2E0D8;
  --input-background-fill: #FFFFFF;
  --button-secondary-background-fill: #FFFFFF;
  --button-secondary-background-fill-hover: #EFEDE6;
  --button-secondary-text-color: #17201B;
  --button-secondary-border-color: #CFCCC2;
}

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 28px 20px 40px !important;
  color: var(--ink);
}

/* Header */
.hdr { padding: 4px 2px 20px; }
.hdr h1 {
  margin: 0 0 6px;
  font-size: 2rem;
  line-height: 1.15;
  font-weight: 700;
  letter-spacing: -0.02em;
  text-wrap: balance;
  color: var(--ink);
}
.hdr p {
  margin: 0 0 16px;
  max-width: 62ch;
  font-size: 1rem;
  line-height: 1.55;
  color: var(--ink-soft);
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}
.legend li {
  margin: 0 !important;
  line-height: 1.2;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px 5px 9px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface);
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--ink);
}
.legend i, .sum .cls i {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 3px;
  flex: none;
}

/* Area kerja */
#workspace { gap: 20px; align-items: flex-start; }
#workspace .block { box-shadow: 0 1px 2px rgba(23, 32, 27, 0.05), 0 6px 18px -8px rgba(23, 32, 27, 0.10); }

#btn-run { font-weight: 700; }
button { transition: background-color 160ms cubic-bezier(0.16, 1, 0.3, 1), border-color 160ms cubic-bezier(0.16, 1, 0.3, 1); }

/* Ringkasan hasil */
.sum, .empty {
  padding: 16px 18px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  color: var(--ink);
}
.sum-line { margin: 0 0 12px; font-size: 0.95rem; line-height: 1.5; }
.sum table { width: 100%; border: 0 !important; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.sum tr, .sum thead, .sum tbody { border: 0 !important; background: transparent !important; }
.sum th, .sum td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; background: transparent !important; }
.sum th {
  padding: 0 0 8px !important;
  border-bottom: 1px solid var(--line) !important;
  font-size: 0.8rem;
  font-weight: 600;
  text-align: left;
  color: var(--ink-soft);
}
.sum td { padding: 9px 0 !important; border-bottom: 1px solid #EFEDE6 !important; font-size: 0.95rem; }
.sum tr:last-child td { border-bottom: 0 !important; padding-bottom: 0 !important; }
.sum .cls { display: inline-flex; align-items: center; gap: 10px; font-weight: 600; }
.sum .num { text-align: right; }
.sum th.num { text-align: right; }

.empty { border-style: dashed; background: transparent; }
.empty p { margin: 0; max-width: 56ch; font-size: 0.925rem; line-height: 1.55; color: var(--ink-soft); }
.empty .empty-title { margin-bottom: 4px; font-weight: 700; color: var(--ink); }

/* Footer */
.ftr { padding: 22px 2px 0; font-size: 0.85rem; color: var(--ink-soft); }

/* Bagian browser yang biasanya terlewat */
::selection { background: var(--ink); color: #fff; }
:focus-visible { outline: 2px solid #2860D8; outline-offset: 2px; }
* { scrollbar-color: #C9C6BB transparent; scrollbar-width: thin; }

@media (max-width: 720px) {
  .gradio-container { padding: 18px 12px 28px !important; }
  .hdr h1 { font-size: 1.6rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; }
}
"""

# Gradio 6 memindahkan theme dan css ke launch(). Kode ini jalan di kedua versi.
if "css" in inspect.signature(gr.Blocks.launch).parameters:
    BLOCKS_KWARGS, LAUNCH_KWARGS = {}, {"theme": THEME, "css": CSS}
else:
    BLOCKS_KWARGS, LAUNCH_KWARGS = {"theme": THEME, "css": CSS}, {}

# Foto contoh: taruh gambar di folder examples/ dan muncul otomatis sebagai pilihan klik.
EXAMPLE_DIR = "examples"
EXAMPLE_FILES = (
    sorted(
        os.path.join(EXAMPLE_DIR, f)
        for f in os.listdir(EXAMPLE_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    if os.path.isdir(EXAMPLE_DIR)
    else []
)

with gr.Blocks(title="Deteksi Material Sampah", **BLOCKS_KWARGS) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=False, elem_id="workspace"):
        with gr.Column(scale=1, min_width=320):
            inp = gr.Image(
                label="Foto sampah",
                type="pil",
                sources=["upload", "webcam", "clipboard"],
                height=380,
            )
            conf = gr.Slider(
                0.05,
                0.9,
                value=DEFAULT_CONF,
                step=0.05,
                label="Confidence minimum",
                info="Naikkan untuk hasil lebih ketat. Turunkan jika objek belum terdeteksi.",
            )
            with gr.Row():
                clear_btn = gr.Button("Hapus", variant="secondary", scale=1)
                run_btn = gr.Button("Deteksi", variant="primary", scale=2, elem_id="btn-run")

        with gr.Column(scale=1, min_width=320):
            out = gr.Image(label="Hasil deteksi", type="pil", interactive=False, height=380)
            summary = gr.HTML(EMPTY_HTML)

    if EXAMPLE_FILES:
        gr.Examples(
            examples=[[p, DEFAULT_CONF] for p in EXAMPLE_FILES],
            inputs=[inp, conf],
            outputs=[out, summary],
            fn=detect,
            run_on_click=True,
            cache_examples=False,
            label="Contoh foto",
        )

    gr.HTML(FOOTER_HTML)

    run_btn.click(detect, [inp, conf], [out, summary])
    inp.upload(detect, [inp, conf], [out, summary])
    conf.release(redetect, [inp, conf], [out, summary])
    clear_btn.click(reset, None, [inp, out, summary])

if __name__ == "__main__":
    demo.launch(**LAUNCH_KWARGS)
