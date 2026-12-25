"""Latih jaringan perancang pajak, lalu adu dengan pencarian langsung di 200 ekonomi baru.

    python latih.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pajak.ekonomi import BATAS, BOBOT, EKOR_PARETO, gini, kesejahteraan, penduduk, reaksi
from pajak.jaringan import MAKS, RENTANG, acak, arah_tarif, latih

AKAR = Path(__file__).parent
PPH = np.array([0, .05, .15, .25, .30])  # tarif UU HPP 2021; lapisan 35% (di atas Rp5 miliar setahun) digabung


def ekonomi_uji(n=200):
    x = acak(np.random.default_rng(12345), n)
    x[:, 0] = np.random.default_rng(54321).uniform(.25, 4, n)  # tanpa kepedulian pada ketimpangan, tidak ada yang perlu dicari
    return x


def nilai(tarif, x):
    return kesejahteraan(np.broadcast_to(tarif, (len(x), 5)), penduduk(x[:, 2]), x[:, 1], x[:, 0])


def cari_langsung(x, awal=(.15, .45, .75), langkah=150):
    """Pembanding: untuk setiap ekonomi, daki skor langsung pada kelima tarif dari tiga titik awal."""
    X = np.repeat(x, len(awal), 0)
    t = np.tile(np.array(awal), len(x))[:, None] * np.ones(5)
    m, v, z0 = np.zeros_like(t), np.zeros_like(t), penduduk(X[:, 2])
    for i in range(1, langkah + 1):
        g = arah_tarif(t, z0, X[:, 1], X[:, 0], .005)
        m, v = .8 * m + .2 * g, .98 * v + .02 * g * g
        t = np.clip(t + .05 * (1 - i / (langkah + 1)) * (m / (1 - .8 ** i)) / (np.sqrt(v / (1 - .98 ** i)) + 1e-8), 0, MAKS)
    s = nilai(t, X).reshape(len(x), -1)
    return t.reshape(len(x), -1, 5)[np.arange(len(x)), s.argmax(1)], s.max(1)


def tarif_tunggal(x):
    """Pembanding sederhana: satu tarif yang sama untuk semua lapisan, dipilih yang terbaik."""
    return np.max([nilai(np.full(5, t), x) for t in np.arange(0, .95, .025)], 0)


def rumus_saez(tarif, x):
    """Tarif puncak menurut rumus Saez (2001): (1 - g) / (1 - g + a * e)."""
    r = reaksi(tarif, penduduk(x[:, 2]), x[:, 1])
    z, u = r["penghasilan"], r["kepuasan"]
    atas = BOBOT * (z > BATAS[-1] * 1.001)
    bobot_sosial = u ** -x[:, :1]
    g = (atas * bobot_sosial).sum(1) / atas.sum(1) / (BOBOT * bobot_sosial).sum(1)
    rata_z = (atas * z).sum(1) / atas.sum(1)
    a = rata_z / (rata_z - BATAS[-1])
    return (1 - g) / (1 - g + a * x[:, 1])


def main():
    x = ekonomi_uji()
    with ProcessPoolExecutor(3) as kolam:
        tugas = kolam.submit(latih, 2500, lapor=500)
        potong = list(kolam.map(cari_langsung, np.array_split(x, 2)))
        jar = tugas.result()
    tarif_terbaik, terbaik = (np.concatenate(p) for p in zip(*potong))
    tarif_jar = jar.tarif(x)
    nol = nilai(np.zeros(5), x)
    calon = {"jaringan": nilai(tarif_jar, x), "tunggal": tarif_tunggal(x), "pph": nilai(PPH, x)}
    puncak = np.maximum(terbaik, calon["jaringan"])  # pencarian langsung pun bisa kurang tepat
    raih = {k: (v - nol) / (puncak - nol) for k, v in calon.items()} | {"langsung": (terbaik - nol) / (puncak - nol)}
    saez = rumus_saez(tarif_jar, x)
    hasil = {
        "ekonomi_uji": len(x),
        "manfaat_diraih": {k: {"median": round(float(np.median(v)), 4), "terburuk_5": round(float(np.quantile(v, .05)), 4)}
                           for k, v in raih.items()},
        "selisih_skor_persen": round(float(np.median((puncak - calon["jaringan"]) / puncak) * 100), 3),
        "saez": {"tarif_jaringan": round(float(tarif_jar[:, -1].mean()), 3), "tarif_rumus": round(float(saez.mean()), 3),
                 "selisih_rata": round(float(np.abs(tarif_jar[:, -1] - saez).mean()), 3)},
        "tarif_total_saja": [round(float(v), 3) for v in jar.tarif([[0, .25, .8]])[0]],
    }
    print(json.dumps(hasil, indent=1))
    contoh = np.array([[0, .25, .8], [1, .25, .8], [4, .4, 1.], [2, .1, .55]])
    z0 = penduduk(contoh[:, 2])
    cek = {"x": contoh.tolist(), "tarif": jar.tarif(contoh).tolist(), "skor": nilai(PPH, contoh).tolist(),
           "gini": [gini(z) for z in z0]}
    (AKAR / "hasil.json").write_text(json.dumps(hasil, indent=2) + "\n")
    (AKAR / "docs/model.json").write_text(json.dumps({
        "W": [np.round(w, 5).tolist() for w in jar.W], "b": [np.round(b, 5).tolist() for b in jar.b],
        "rentang": RENTANG, "maks": MAKS, "batas": BATAS.tolist(), "bobot": BOBOT.tolist(),
        "normal": penduduk(1.).__truediv__(3 * EKOR_PARETO).tolist(), "ekor": EKOR_PARETO.tolist(),
        "pph": PPH.tolist(), "hasil": hasil, "cek": cek}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
