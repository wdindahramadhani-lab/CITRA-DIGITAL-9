import base64
import io
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

DASAR = Path(__file__).parent
app = Flask(__name__, template_folder=str(DASAR), static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

# Konstanta harus sama dengan notebook pelatihan
IMG_SIZE = 256
SUDUT = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
JARAK = [1, 2, 4]
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
LBP_MULTI = [(8, 1), (16, 2), (24, 3)]
BIN_H, BIN_S = 12, 8

DIM_LBP = sum(P + 2 for P, _ in LBP_MULTI)
DIM_GLCM = len(PROPS) * len(JARAK) * len(SUDUT)
DIM_WARNA = 6 + BIN_H + BIN_S
DIM_TOTAL = DIM_LBP + DIM_GLCM + DIM_WARNA


# ---------------------------------------------------------------- model
@lru_cache
def muat_model():
    return joblib.load(DASAR / "model_tenun_final.pkl")


def info_model():
    try:
        paket = muat_model()
        return {"kelas": list(paket["KELAS"]), "model": type(paket["model"]).__name__}
    except Exception:
        return {"kelas": [], "model": "-"}


# ---------------------------------------------------------------- citra
def muat_rgb(file):
    img = Image.open(file)
    img.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def praproses(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def ke_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def normal_8bit(peta):
    return (peta / max(peta.max(), 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- fitur
def lbp(gray, P, R):
    peta = local_binary_pattern(gray, P=P, R=R, method="uniform")
    h = np.histogram(peta.ravel(), bins=P + 2, range=(0, P + 2))[0].astype(float)
    return peta, h / (h.sum() + 1e-7)


def glcm(gray):
    q = (gray // 8).astype(np.uint8)  # 32 level
    g = graycomatrix(q, distances=JARAK, angles=SUDUT, levels=32, symmetric=True, normed=True)
    return g, np.concatenate([graycoprops(g, p).ravel() for p in PROPS])


def fitur_warna(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    f = []
    for c in range(3):
        f += [hsv[..., c].mean() / 255, hsv[..., c].std() / 255]
    h = np.histogram(hsv[..., 0], bins=BIN_H, range=(0, 180))[0].astype(float)
    s = np.histogram(hsv[..., 1], bins=BIN_S, range=(0, 256))[0].astype(float)
    return np.concatenate([f, h / (h.sum() + 1e-7), s / (s.sum() + 1e-7)])


def ekstrak(rgb):
    """Satu kali ekstraksi: vektor fitur + bahan untuk ditampilkan."""
    gray, kontras = praproses(rgb)
    peta8, h8 = lbp(kontras, 8, 1)
    hist_lbp = [h8] + [lbp(kontras, P, R)[1] for P, R in LBP_MULTI[1:]]
    g, v_glcm = glcm(kontras)
    vektor = np.concatenate(hist_lbp + [v_glcm, fitur_warna(rgb)])
    return {
        "vektor": vektor,
        "gray": gray,
        "kontras": kontras,
        "peta_lbp": normal_8bit(peta8),
        "glcm": v_glcm.reshape(len(PROPS), -1).mean(axis=1),
    }


def prediksi(vektor):
    paket = muat_model()
    x = np.nan_to_num(vektor[None, :])[:, paket["KOLOM_EXT"][paket["best_ext"]]]
    model = paket["model"]
    kelas = paket["KELAS"][int(model.predict(x)[0])]
    return kelas, np.ravel(model.decision_function(x)).astype(float)


def keyakinan(d):
    """Kembalikan (persen keyakinan, skor/margin). Perkiraan dari decision_function."""
    if d.size == 1:  # biner: sigmoid
        p = 1 / (1 + np.exp(-d[0]))
        return round(float(max(p, 1 - p)) * 100, 1), float(d[0])
    e = np.exp(d - d.max())  # multikelas: softmax
    p = e / e.sum()
    urut = np.sort(d)
    return round(float(p.max()) * 100, 1), float(urut[-1] - urut[-2])


# ---------------------------------------------------------------- ringkasan warna
def nama_warna(h, s, v):
    if v < 15:
        return "Hitam"
    if s < 12:
        return "Putih" if v > 85 else "Abu-abu"
    batas = [(15, "Merah"), (45, "Jingga"), (70, "Kuning"), (165, "Hijau"),
             (200, "Cyan"), (260, "Biru"), (290, "Ungu"), (345, "Merah muda")]
    for b, n in batas:
        if h < b:
            return n
    return "Merah"


def ringkas_hsv(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rad = hsv[..., 0].astype(float) * np.pi / 90  # OpenCV: 0-179 -> 0-360 derajat
    h = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)
    s = float(hsv[..., 1].mean()) / 255 * 100
    v = float(hsv[..., 2].mean()) / 255 * 100

    hist = np.histogram(hsv[..., 0], bins=BIN_H, range=(0, 180))[0].astype(float)
    hist = hist / hist.sum() * 100
    tinggi = hist.max() or 1
    lebar = 360 / BIN_H
    return {
        "h": round(h), "s": round(s, 1), "v": round(v, 1),
        "nama": nama_warna(h, s, v),
        "hist": [{"deg": int((i + 0.5) * lebar), "persen": round(float(p), 1),
                  "tinggi": max(round(float(p) / tinggi * 100), 3)}
                 for i, p in enumerate(hist)],
    }


def warna_dominan(rgb, k=4):
    kecil = cv2.resize(rgb, (64, 64)).reshape(-1, 3).astype(np.float32)
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, label, pusat = cv2.kmeans(kecil, k, None, kriteria, 3, cv2.KMEANS_PP_CENTERS)
    jumlah = np.bincount(label.ravel(), minlength=k)
    return [{"hex": "#%02x%02x%02x" % tuple(int(c) for c in pusat[i]),
             "persen": round(float(jumlah[i] / jumlah.sum() * 100), 1)}
            for i in np.argsort(-jumlah) if jumlah[i] > 0]


def ringkas_tekstur(rata):
    p = dict(zip(PROPS, rata))
    return [
        ("Kontras", round(float(p["contrast"]), 2)),
        ("Homogenitas", round(float(p["homogeneity"]), 3)),
        ("Energi", round(float(p["energy"]), 3)),
        ("Korelasi", round(float(p["correlation"]), 3)),
    ]


# ---------------------------------------------------------------- route
@app.route("/<any('style.css', 'images.jpg'):nama>")
def aset(nama):
    return send_from_directory(DASAR, nama)


@app.route("/")
def beranda():
    return render_template("index.html", hal="beranda", info=info_model(), dim=DIM_TOTAL)


@app.route("/klasifikasi", methods=["GET", "POST"])
def klasifikasi():
    hasil = []
    for file in request.files.getlist("foto"):
        if not file.filename:
            continue
        try:
            rgb = muat_rgb(file)
        except Exception:
            hasil.append({"nama": file.filename, "gagal": True})
            continue
        try:
            e = ekstrak(rgb)
            kelas, d = prediksi(e["vektor"])
        except Exception:
            hasil.append({"nama": file.filename, "gagal": True})
            continue
        yakin, skor = keyakinan(d)
        hasil.append({
            "nama": file.filename,
            "gambar": ke_url(rgb),
            "clahe": ke_url(e["kontras"]),
            "lbp": ke_url(e["peta_lbp"]),
            "kelas": kelas,
            "yakin": yakin,
            "skor": round(skor, 3),
            "ragu": abs(skor) < 0.3,
            "hsv": ringkas_hsv(rgb),
            "warna": warna_dominan(rgb),
            "tekstur": ringkas_tekstur(e["glcm"]),
        })
    return render_template("index.html", hal="klasifikasi", hasil=hasil,
                           dikirim=request.method == "POST")


@app.route("/fitur", methods=["GET", "POST"])
def fitur():
    gambar, error = [], None
    file = request.files.get("foto")
    if file and file.filename:
        try:
            rgb = muat_rgb(file)
            gray, kontras = praproses(rgb)
            peta = normal_8bit(lbp(kontras, 8, 1)[0])
            h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
            penuh = np.full_like(h, 255)
            hue = cv2.cvtColor(cv2.merge([h, penuh, penuh]), cv2.COLOR_HSV2RGB)
            gambar = [(n, ke_url(g), ket) for n, g, ket in [
                ("Asli", rgb, f"{IMG_SIZE}×{IMG_SIZE} piksel"),
                ("Grayscale", gray, "Dasar untuk fitur tekstur"),
                ("CLAHE", kontras, "Kontras lokal dipertegas"),
                ("LBP", peta, "Pola tekstur lokal (8, 1)"),
                ("Hue", hue, "Rona warna, tanpa kecerahan"),
                ("Saturation", s, "Terang = warna pekat"),
                ("Value", v, "Terang = warna cerah"),
            ]]
        except Exception:
            error = "Gambar gagal dibaca. Coba file JPG atau PNG lain."
    return render_template("index.html", hal="fitur", gambar=gambar, error=error)


@app.route("/tentang")
def tentang():
    return render_template(
        "index.html", hal="tentang", info=info_model(), dim=DIM_TOTAL,
        dims={"lbp": DIM_LBP, "glcm": DIM_GLCM, "warna": DIM_WARNA},
        lbp_multi=LBP_MULTI, jarak=JARAK, props=PROPS, ukuran=IMG_SIZE)


if __name__ == "__main__":
    app.run()