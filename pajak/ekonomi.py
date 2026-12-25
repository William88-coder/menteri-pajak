"""Ekonomi kecil: warga memilih seberapa banyak bekerja setelah melihat tarif pajak.

Setiap warga punya penghasilan potensial `z0`, yaitu penghasilannya kalau tidak ada pajak.
Kepuasannya adalah uang yang dibawa pulang dikurangi lelah bekerja:

    u = konsumsi - z0 * (z / z0) ** (1 + 1/e) / (1 + 1/e)

`e` adalah elastisitas: makin besar, makin mudah orang mengurangi kerja saat tarif naik.
Seluruh pajak dibagi rata sebagai bantuan tunai. Satuan uang: juta rupiah per bulan.
"""
from statistics import NormalDist

import numpy as np

BATAS = np.array([0., 4.5, 9.5, 25., 46.])  # awal setiap lapisan, mengikuti PTKP dan lapisan PPh
MEDIAN = 3.


def _titik(badan=150, ekor=50):
    """Titik-titik wakil penduduk beserta bobotnya. 5% teratas diwakili lebih rapat, sampai 1 dari 100.000."""
    tepi = np.append(np.linspace(0, .95, badan + 1), 1 - np.geomspace(.05, 1e-5, ekor + 1)[1:])
    tengah = np.append((tepi[:badan] + tepi[1:badan + 1]) / 2,
                       1 - np.sqrt((1 - tepi[badan:-1]) * (1 - tepi[badan + 1:])))
    return tengah, np.diff(tepi) / tepi[-1]


POSISI, BOBOT = _titik()
_NORMAL = np.array([NormalDist().inv_cdf(min(p, .95)) for p in POSISI])
EKOR_PARETO = np.maximum(.05 / (1 - POSISI), 1) ** .5


def penduduk(sebaran):
    """Penghasilan potensial: lognormal, dengan 5% teratas mengikuti sebaran Pareto (pangkat 2)."""
    return MEDIAN * np.exp(np.multiply.outer(np.asarray(sebaran, float), _NORMAL)) * EKOR_PARETO


def rata(x):
    return (x * BOBOT).sum(-1, keepdims=True)


def pajak(z, tarif):
    """Pajak bertingkat. `tarif` (..., 5) dan `z` (..., n)."""
    atas = np.append(BATAS[1:], np.inf)
    return sum(tarif[..., k, None] * np.clip(z - BATAS[k], 0, atas[k] - BATAS[k]) for k in range(len(BATAS)))


def reaksi(tarif, z0, e):
    """Pilihan terbaik setiap warga, dihitung pasti: calon terbaik di setiap lapisan lalu dibandingkan."""
    tarif, z0 = np.asarray(tarif, float), np.asarray(z0, float)
    e = np.asarray(e, float)[..., None]
    atas = np.append(BATAS[1:], np.inf)
    terbaik_u, terbaik_z = None, None
    for k in range(len(BATAS)):
        z = np.clip(z0 * (1 - tarif[..., k, None]) ** e, BATAS[k], atas[k])
        u = z - pajak(z, tarif) - z0 * (z / z0) ** (1 + 1 / e) / (1 + 1 / e)
        if terbaik_u is None:
            terbaik_u, terbaik_z = u, z
        else:
            lebih = u > terbaik_u
            terbaik_u, terbaik_z = np.where(lebih, u, terbaik_u), np.where(lebih, z, terbaik_z)
    setoran = pajak(terbaik_z, tarif)
    bantuan = rata(setoran)
    return {"penghasilan": terbaik_z, "pajak": setoran, "bantuan": bantuan[..., 0],
            "bersih": terbaik_z - setoran + bantuan, "kepuasan": terbaik_u + bantuan}


def skor(kepuasan, peduli):
    """Kesejahteraan setara (Atkinson): bila semua orang sama rata, berapa nilainya bagi tiap orang.

    `peduli` = 0 berarti hanya totalnya yang penting; makin besar, makin berat nilai warga termiskin.
    """
    r = np.asarray(peduli, float)[..., None]
    log_u = np.log(np.maximum(kepuasan, 1e-9))
    dekat = np.abs(1 - r) < 1e-6
    a = np.where(dekat, 1., 1 - r)
    puncak = (a * log_u).max(-1, keepdims=True)
    pangkat = (np.log(rata(np.exp(a * log_u - puncak))) + puncak) / a
    return np.exp(np.where(dekat, rata(log_u), pangkat))[..., 0]


def kesejahteraan(tarif, z0, e, peduli):
    return skor(reaksi(tarif, z0, e)["kepuasan"], peduli)


def gini(x):
    """Ketimpangan 0 (sama rata) sampai 1. Urutan warga tidak berubah oleh pajak, jadi `x` sudah terurut."""
    kumulatif = np.append(0, np.cumsum(x * BOBOT)) / (x * BOBOT).sum()
    return float(1 - (BOBOT * (kumulatif[1:] + kumulatif[:-1])).sum())
