"""
Convolutional Block Attention Module (CBAM) untuk YOLO11 (Ultralytics).

Referensi: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.

Isi file ini:
- CBAM            : modul attention (channel attention lalu spatial attention)
- register_cbam() : mendaftarkan CBAM ke parser model Ultralytics
- build_cbam_yaml(): membuat file yaml YOLO11-CBAM sesuai scale model (n/s/m/l/x)
- load_pretrained_into_cbam(): transfer bobot pretrained YOLO11 ke model YOLO11-CBAM

File ini WAJIB di-import sebelum membuat, melatih, atau me-load model .pt hasil
eksperimen CBAM, karena class CBAM ikut tersimpan di dalam checkpoint.
"""

import copy
from pathlib import Path

import torch
import torch.nn as nn
import yaml


class ChannelAttention(nn.Module):
    """Channel attention: avg-pool dan max-pool lewat MLP yang sama, lalu dijumlah."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        return torch.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """Spatial attention: rata-rata dan maksimum antar channel, lalu konvolusi 7x7."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))


class CBAM(nn.Module):
    """
    CBAM dengan sambungan residual ber-gate: out = x + gamma * CBAM(x).

    gamma diinisialisasi 0 sehingga di awal training CBAM berperilaku seperti identitas.
    Tujuannya supaya bobot pretrained YOLO11 di neck dan head tidak "kaget" waktu fine-tuning,
    lalu model belajar sendiri seberapa besar attention dipakai. Set residual=False kalau
    ingin bentuk CBAM murni seperti di paper (out = CBAM(x)).

    Argumen (urutan sama dengan yang ditulis di yaml):
        c1          : jumlah channel input (= output)
        reduction   : rasio reduksi MLP channel attention
        kernel_size : ukuran kernel spatial attention
        residual    : pakai residual ber-gate atau tidak
    """

    def __init__(self, c1, reduction=16, kernel_size=7, residual=True):
        super().__init__()
        self.ca = ChannelAttention(c1, reduction)
        self.sa = SpatialAttention(kernel_size)
        self.residual = residual
        if residual:
            self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        if self.residual:
            return x + self.gamma * out
        return out


def register_cbam():
    """Daftarkan CBAM ke namespace parser model Ultralytics (ultralytics.nn.tasks)."""
    import ultralytics.nn.tasks as tasks

    tasks.CBAM = CBAM
    return tasks


# Kanal output dasar P3/P4/P5 di yolo11.yaml (sebelum dikali width multiplier)
_BASE_CHANNELS = {"P3": 256, "P4": 512, "P5": 1024}


def _scaled_channels(c, width, max_channels):
    from ultralytics.utils.ops import make_divisible

    return make_divisible(min(c, max_channels) * width, 8)


def build_cbam_yaml(scale="s", nc=6, out_path="yolo11-cbam.yaml", reduction=16, kernel_size=7, residual=True):
    """
    Bikin yaml YOLO11-CBAM untuk scale tertentu.

    CBAM disisipkan di tiga output neck (P3, P4, P5) tepat sebelum layer Detect.
    Layer 0-22 identik dengan yolo11.yaml, sehingga bobot pretrained bisa ditransfer
    utuh; CBAM jadi layer 23-25 dan Detect pindah ke index 26.
    """
    import ultralytics

    base_yaml = Path(ultralytics.__file__).parent / "cfg" / "models" / "11" / "yolo11.yaml"
    cfg = yaml.safe_load(base_yaml.read_text())
    depth, width, max_ch = cfg["scales"][scale]

    head = cfg["head"]
    assert head[-1][2] == "Detect" and head[-1][0] == [16, 19, 22], "Struktur yolo11.yaml berubah, cek ulang."
    head = head[:-1]
    for src, key in [(16, "P3"), (19, "P4"), (22, "P5")]:
        ch = _scaled_channels(_BASE_CHANNELS[key], width, max_ch)
        head.append([src, 1, "CBAM", [ch, reduction, kernel_size, residual]])
    head.append([[23, 24, 25], 1, "Detect", ["nc"]])

    new_cfg = {
        "nc": nc,
        "depth_multiple": depth,
        "width_multiple": width,
        "max_channels": max_ch,
        "backbone": cfg["backbone"],
        "head": head,
    }
    # Ultralytics membaca scale dari nama file / key 'scale'; dengan depth/width eksplisit cukup aman.
    Path(out_path).write_text(yaml.safe_dump(new_cfg, sort_keys=False, default_flow_style=None))
    return str(out_path)


def load_pretrained_into_cbam(yolo_model, pretrained="yolo11s.pt", detect_old=23, detect_new=26, verbose=True):
    """
    Transfer bobot pretrained ke model YOLO11-CBAM.

    1. yolo_model.load(pretrained) mentransfer layer yang key dan shape-nya cocok (layer 0-22).
       Langkah ini juga menyimpan checkpoint di objek YOLO sehingga trainer Ultralytics
       memakai bobot ini (tidak membangun ulang model dari nol).
    2. Bobot Detect lama (model.23.*) dipetakan ulang ke model.26.* lalu dimuat untuk
       tensor yang shape-nya cocok (layer klasifikasi akhir beda karena nc=6 vs 80).
    Return: dict ringkasan jumlah tensor yang berhasil ditransfer.
    """
    from ultralytics.nn.tasks import load_checkpoint

    yolo_model.load(pretrained)
    ckpt_model, _ = load_checkpoint(pretrained)
    src = ckpt_model.float().state_dict()
    dst = yolo_model.model.state_dict()

    remapped = {}
    for k, v in src.items():
        prefix = f"model.{detect_old}."
        if k.startswith(prefix):
            remapped[f"model.{detect_new}." + k[len(prefix):]] = v
    matched = {k: v for k, v in remapped.items() if k in dst and dst[k].shape == v.shape}
    dst.update(matched)
    yolo_model.model.load_state_dict(dst)

    # hitung total tensor yang sama persis dengan pretrained
    final = yolo_model.model.state_dict()
    same = 0
    for k, v in final.items():
        sk = k
        if k.startswith(f"model.{detect_new}."):
            sk = f"model.{detect_old}." + k[len(f'model.{detect_new}.'):]
        elif k.startswith(f"model.{detect_old}.") or k.startswith("model.24.") or k.startswith("model.25."):
            continue  # layer CBAM
        if sk in src and src[sk].shape == v.shape and torch.equal(src[sk].to(v.dtype), v):
            same += 1
    cbam_tensors = sum(1 for k in final if k.split(".")[1] in {"23", "24", "25"})
    summary = {
        "tensor_total_model": len(final),
        "tensor_dari_pretrained": same,
        "tensor_cbam_baru": cbam_tensors,
        "tensor_detect_dipetakan": len(matched),
    }
    if verbose:
        print("Transfer bobot pretrained ke YOLO11-CBAM:", summary)
    return summary
