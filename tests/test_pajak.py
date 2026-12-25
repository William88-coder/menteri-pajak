import numpy as np
import pytest

from pajak.ekonomi import BATAS, BOBOT, gini, kesejahteraan, pajak, penduduk, reaksi, skor
from pajak.jaringan import Jaringan, arah_tarif, acak

Z = penduduk(.8)


def test_pajak_bertingkat_dihitung_per_lapisan():
    t = np.array([0, .05, .15, .25, .3])
    assert pajak(np.array([10.]), t)[0] == pytest.approx(5 * .05 + .5 * .15)


def test_tanpa_pajak_semua_bekerja_penuh():
    r = reaksi(np.zeros(5), Z, .3)
    assert np.allclose(r["penghasilan"], Z) and np.allclose(r["bersih"], Z)


def test_pilihan_warga_sama_dengan_pencarian_menyeluruh():
    rng = np.random.default_rng(0)
    for _ in range(5):
        t, e, z0 = rng.uniform(0, .9, 5), rng.uniform(.1, .6), np.sort(rng.choice(Z, 200))
        kisi = np.concatenate([np.linspace(1e-6, 1.01, 8001)[:, None] * z0,
                               np.broadcast_to(BATAS[1:, None], (4, 200))])
        u = kisi - pajak(kisi.T, t).T - z0 * (kisi / z0) ** (1 + 1 / e) / (1 + 1 / e)
        r = reaksi(t, z0, e)
        assert np.all(r["kepuasan"] - r["bantuan"] >= u.max(0) - 1e-9)
        assert np.allclose(r["kepuasan"] - r["bantuan"], u.max(0), rtol=1e-4, atol=1e-4)


def test_uang_tidak_hilang_atau_muncul():
    r = reaksi(np.array([.3, .1, .5, .2, .6]), Z, .4)
    assert BOBOT.sum() == pytest.approx(1)
    assert r["bersih"] @ BOBOT == pytest.approx(r["penghasilan"] @ BOBOT)


def test_puncak_kurva_laffer_sesuai_teori():
    # Tarif tunggal yang memungut pajak terbanyak adalah 1 / (1 + e).
    for e in (.2, .5):
        t = np.linspace(.3, .94, 641)
        setoran = reaksi(np.repeat(t[:, None], 5, 1), Z, np.full(641, e))["bantuan"]
        assert t[setoran.argmax()] == pytest.approx(1 / (1 + e), abs=.002)


def test_skor():
    u = np.linspace(1, 9, len(BOBOT))
    assert skor(u, 0) == pytest.approx(u @ BOBOT) and skor(u, 1) == pytest.approx(np.exp(np.log(u) @ BOBOT))
    assert skor(np.full(len(BOBOT), 7.), 3) == pytest.approx(7)
    assert skor(u, 1 + 1e-5) == pytest.approx(skor(u, 1), abs=1e-3)
    assert skor(u, 0) > skor(u, 1) > skor(u, 3) and gini(np.ones(len(BOBOT))) == pytest.approx(0)


def test_tanpa_peduli_ketimpangan_pajak_hanya_merugikan():
    assert kesejahteraan(np.zeros(5), Z, .3, 0) > kesejahteraan(np.full(5, .3), Z, .3, 0)


def test_gradien_jaringan():
    jar, x = Jaringan(ukuran=(3, 4, 4, 5)), acak(np.random.default_rng(1), 6)
    c = np.random.default_rng(2).normal(size=(6, 5))
    lapis, y = jar.maju(x)
    G = jar.mundur(lapis, y, c)
    for p, g in zip(jar.W + jar.b, G):
        i = np.unravel_index(np.abs(g).argmax(), g.shape)
        p[i] += 1e-6; naik = (c * jar.tarif(x)).sum() / 6
        p[i] -= 2e-6; turun = (c * jar.tarif(x)).sum() / 6
        p[i] += 1e-6
        assert g[i] == pytest.approx((naik - turun) / 2e-6, rel=1e-4)


def test_arah_tarif_menunjuk_ke_skor_lebih_tinggi():
    t, z0, e, r = np.full((1, 5), .3), Z[None], np.array([.25]), np.array([1.])
    g = arah_tarif(t, z0, e, r)
    assert kesejahteraan(t + .02 * g / np.abs(g).max(), z0, e, r)[0] > kesejahteraan(t, z0, e, r)[0]
