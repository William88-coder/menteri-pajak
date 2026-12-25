// Salinan pajak/ekonomi.py dan pajak/jaringan.py untuk browser.
class Ekonomi {
  constructor(model) { Object.assign(this, model); this.n = this.bobot.length; }
  penduduk(sebaran) { return this.normal.map((s, i) => 3 * Math.pow(s, sebaran) * this.ekor[i]); }
  rata(x) { return x.reduce((a, v, i) => a + v * this.bobot[i], 0); }
  pajak(z, t) {
    let p = 0;
    for (let k = 0; k < 5; k++) p += t[k] * Math.max(0, Math.min(z, this.batas[k + 1] ?? Infinity) - this.batas[k]);
    return p;
  }
  reaksi(t, z0, e) {
    const q = 1 + 1 / e, z = [], u = [], setor = [];
    for (const s of z0) {
      let bu = -Infinity, bz = 0;
      for (let k = 0; k < 5; k++) {
        const c = Math.min(Math.max(s * Math.pow(1 - t[k], e), this.batas[k]), this.batas[k + 1] ?? Infinity);
        const v = c - this.pajak(c, t) - s * Math.pow(c / s, q) / q;
        if (v > bu) { bu = v; bz = c; }
      }
      z.push(bz); u.push(bu); setor.push(this.pajak(bz, t));
    }
    const bantuan = this.rata(setor);
    return { z, setor, bantuan, bersih: z.map((v, i) => v - setor[i] + bantuan), u: u.map(v => v + bantuan) };
  }
  skor(u, r) {
    if (Math.abs(1 - r) < 1e-6) return Math.exp(this.rata(u.map(Math.log)));
    return Math.pow(this.rata(u.map(v => Math.pow(v, 1 - r))), 1 / (1 - r));
  }
  gini(x) {
    const total = this.rata(x); let kum = 0, luas = 0;
    x.forEach((v, i) => { const baru = kum + v * this.bobot[i] / total; luas += this.bobot[i] * (kum + baru); kum = baru; });
    return 1 - luas;
  }
  tarifAI(x) {
    let h = Object.values(this.rentang).map(([a, b], i) => 2 * (x[i] - a) / (b - a) - 1);
    this.W.forEach((W, l) => {
      h = this.b[l].map((b, j) => h.reduce((s, v, i) => s + v * W[i][j], b))
        .map(v => l < this.W.length - 1 ? Math.tanh(v) : this.maks / (1 + Math.exp(-v)));
    });
    return h;
  }
}
