"""Jaringan saraf NumPy: tiga ciri ekonomi masuk, lima tarif pajak keluar.

Tidak ada contoh jawaban. Jaringan mengusulkan tarif, simulasi memberi skor, dan perubahan
skor akibat menggeser setiap tarif sedikit dirambatkan mundur untuk memperbaiki bobot.
"""
import numpy as np

from .ekonomi import kesejahteraan, penduduk

RENTANG = {"peduli": (0., 4.), "elastisitas": (.1, .6), "sebaran": (.5, 1.1)}
MAKS = .95


def acak(rng, n):
    x = np.stack([rng.uniform(*r, n) for r in RENTANG.values()], 1)
    x[: n // 8, 0] = 0  # sebagian ekonomi hanya mementingkan total, supaya ujung rentang ikut dipelajari
    return x


def skala(x):
    bawah, atas = np.array(list(RENTANG.values())).T
    return 2 * (x - bawah) / (atas - bawah) - 1


class Jaringan:
    def __init__(self, ukuran=(3, 32, 32, 5), benih=0):
        rng = np.random.default_rng(benih)
        self.W = [rng.normal(0, a ** -.5, (a, b)) for a, b in zip(ukuran, ukuran[1:])]
        self.b = [np.zeros(b) for b in ukuran[1:]]
        self.W[-1] *= .1

    def maju(self, x):
        lapis = [skala(np.atleast_2d(x))]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            lapis.append(np.tanh(lapis[-1] @ W + b))
        return lapis, MAKS / (1 + np.exp(-(lapis[-1] @ self.W[-1] + self.b[-1])))

    def tarif(self, x):
        return self.maju(x)[1]

    def mundur(self, lapis, y, dy):
        d, gW, gb = dy * y * (1 - y / MAKS), [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, lapis[i].T @ d / len(d))
            gb.insert(0, d.mean(0))
            d = (d @ self.W[i].T) * (1 - lapis[i] ** 2)
        return gW + gb


def arah_tarif(tarif, z0, e, peduli, geser=.01):
    """Seberapa besar skor (relatif) berubah kalau setiap tarif digeser sedikit."""
    n, k = tarif.shape
    g = np.eye(k) * geser
    coba = np.concatenate([tarif[:, None] + g, tarif[:, None] - g], 1)
    s = kesejahteraan(coba, z0[:, None], np.repeat(e[:, None], 2 * k, 1), np.repeat(peduli[:, None], 2 * k, 1))
    return (s[:, :k] - s[:, k:]) / (2 * geser) / s.mean(1, keepdims=True)


def latih(langkah=3000, ukuran_kelompok=64, laju=4e-3, benih=0, lapor=None):
    rng, jar = np.random.default_rng(benih), Jaringan(benih=benih)
    P = jar.W + jar.b
    m, v = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    for t in range(1, langkah + 1):
        x = acak(rng, ukuran_kelompok)
        lapis, y = jar.maju(x)
        G = jar.mundur(lapis, y, arah_tarif(y, penduduk(x[:, 2]), x[:, 1], x[:, 0]))
        lr = laju * .5 * (1 + np.cos(np.pi * t / langkah))
        for p, g, mi, vi in zip(P, G, m, v):  # Adam, menaiki skor
            mi += .1 * (g - mi)
            vi += .001 * (g * g - vi)
            p += lr * (mi / (1 - .9 ** t)) / (np.sqrt(vi / (1 - .999 ** t)) + 1e-8)
        if lapor and t % lapor == 0:
            print(t, np.round(jar.tarif([[1, .25, .8]])[0], 2), flush=True)
    return jar
