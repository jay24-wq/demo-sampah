import html
import io
import os

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

import cbam

IOU = 0.7
IMGSZ = 640
DEFAULT_CONF = 0.25
MODEL_PATH = "E4_cbam_aug_best.pt"

st.set_page_config(
    page_title="Deteksi Material Sampah",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Model (dimuat sekali, dipakai ulang di setiap rerun Streamlit)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    cbam.register_cbam()  # wajib sebelum memuat model CBAM
    return YOLO(MODEL_PATH)


model = load_model()

# ---------------------------------------------------------------------------
# Warna kelas. Dipakai sama persis di legenda, kotak deteksi, dan ringkasan.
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


def md(markup):
    """Render HTML lewat st.markdown. Baris dirapikan supaya Markdown tidak
    menganggap indentasi sebagai blok kode."""
    flat = " ".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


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


def header_html():
    return f"""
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
# Inferensi. Hasil di-cache per (isi gambar, confidence), jadi rerun Streamlit
# karena interaksi lain tidak menjalankan model dua kali.
# ---------------------------------------------------------------------------
def open_image(raw):
    img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img).convert("RGB")


@st.cache_data(show_spinner=False, max_entries=32)
def run_detection(raw, conf):
    image = open_image(raw)
    res = model.predict(image, conf=conf, iou=IOU, imgsz=IMGSZ, verbose=False)[0]

    names = model.names
    dets = []
    for c, s, xyxy in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
        idx = int(c)
        name = names[idx]
        dets.append({"name": name, "conf": float(s), "box": xyxy, "color": color_for(name, idx)})
    dets.sort(key=lambda d: -d["conf"])
    return dets


def show_image(img):
    try:
        st.image(img, use_container_width=True)
    except TypeError:  # Streamlit versi baru yang sudah menghapus parameter lama
        st.image(img, width="stretch")


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --ink: #17201B;
  --ink-soft: #4A5650;
  --line: #E2E0D8;
  --paper: #F6F5F1;
  --surface: #FFFFFF;
}

html, body, .stApp, [class*="st-"], button, input, textarea {
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); }
.block-container { max-width: 1120px !important; padding: 28px 20px 40px !important; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Pastikan semua teks terbaca walau tema gelap bawaan Streamlit yang aktif */
.stApp, .stApp p, .stApp li, .stApp label,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label, [data-testid="stRadio"] label p,
[data-testid="stMarkdownContainer"],
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--ink); }

[data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] * { color: var(--ink-soft) !important; }
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
  background: var(--surface) !important;
  border: 1px solid #CFCCC2 !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stCameraInput"] button,
[data-testid="stCameraInput"] button * { color: var(--ink) !important; }

[data-baseweb="select"] > div { background: var(--surface) !important; }
[data-baseweb="select"] *, [data-baseweb="menu"] * { color: var(--ink) !important; }
[data-baseweb="menu"] { background: var(--surface) !important; }

/* Header */
.hdr { padding: 4px 2px 20px; }
.hdr h1 {
  margin: 0 0 6px;
  padding: 0;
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

/* Kartu kerja */
[data-testid="stHorizontalBlock"] { gap: 20px; }
[data-testid="stFileUploader"] section,
[data-testid="stCameraInput"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
}
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line); }
.stButton > button {
  font-weight: 600;
  border-radius: 12px;
  border: 1px solid #CFCCC2;
  background: var(--surface);
  color: var(--ink);
  transition: background-color 160ms cubic-bezier(0.16, 1, 0.3, 1), border-color 160ms cubic-bezier(0.16, 1, 0.3, 1);
}
.stButton > button:hover { background: #EFEDE6; border-color: #CFCCC2; color: var(--ink); }
.field-label { margin: 0 0 2px; font-size: 0.875rem; font-weight: 600; color: var(--ink); }
.field-info { margin: 0 0 6px; font-size: 0.8rem; line-height: 1.45; color: var(--ink-soft); }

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
.sum .num, .sum th.num { text-align: right; }

.empty { border-style: dashed; background: transparent; }
.empty p { margin: 0; max-width: 56ch; font-size: 0.925rem; line-height: 1.55; color: var(--ink-soft); }
.empty .empty-title { margin-bottom: 4px; font-weight: 700; color: var(--ink); }

/* Footer */
.ftr { padding: 22px 2px 0; font-size: 0.85rem; color: var(--ink-soft); }

::selection { background: var(--ink); color: #fff; }
:focus-visible { outline: 2px solid #2860D8; outline-offset: 2px; }

@media (max-width: 720px) {
  .block-container { padding: 18px 12px 28px !important; }
  .hdr h1 { font-size: 1.6rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; }
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# Foto contoh: taruh gambar di folder examples/ dan muncul otomatis sebagai pilihan.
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

# Counter untuk mereset widget upload/kamera (tombol Hapus).
st.session_state.setdefault("reset_n", 0)

# ---------------------------------------------------------------------------
# Tata letak
# ---------------------------------------------------------------------------
md(header_html())

left, right = st.columns(2, gap="large")

raw = None  # isi byte gambar yang akan dideteksi

with left:
    sources = ["Unggah", "Kamera"] + (["Contoh"] if EXAMPLE_FILES else [])
    source = st.radio(
        "Sumber foto",
        sources,
        horizontal=True,
        label_visibility="collapsed",
        key=f"source_{st.session_state.reset_n}",
    )

    if source == "Unggah":
        up = st.file_uploader(
            "Foto sampah",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_{st.session_state.reset_n}",
        )
        if up is not None:
            raw = up.getvalue()
    elif source == "Kamera":
        cam = st.camera_input(
            "Foto sampah",
            key=f"camera_{st.session_state.reset_n}",
        )
        if cam is not None:
            raw = cam.getvalue()
    else:
        chosen = st.selectbox(
            "Contoh foto",
            EXAMPLE_FILES,
            format_func=os.path.basename,
            key=f"example_{st.session_state.reset_n}",
        )
        if chosen:
            with open(chosen, "rb") as fh:
                raw = fh.read()
            show_image(open_image(raw))

    md(
        """
        <p class="field-label">Confidence minimum</p>
        <p class="field-info">Naikkan untuk hasil lebih ketat. Turunkan jika objek belum terdeteksi.</p>
        """
    )
    conf = st.slider(
        "Confidence minimum",
        min_value=0.05,
        max_value=0.90,
        value=DEFAULT_CONF,
        step=0.05,
        label_visibility="collapsed",
    )

    if st.button("Hapus", use_container_width=True):
        st.session_state.reset_n += 1
        st.rerun()

with right:
    st.markdown("**Hasil deteksi**")
    if raw is None:
        md(EMPTY_HTML)
    else:
        try:
            with st.spinner("Mendeteksi..."):
                dets = run_detection(raw, conf)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Deteksi gagal: {exc}")
        else:
            show_image(draw_detections(open_image(raw), dets))
            md(summary_html(dets, conf))

md(FOOTER_HTML)