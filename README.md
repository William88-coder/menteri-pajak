# Menteri Pajak

Kalau pajak dinaikkan, siapa yang untung dan siapa yang rugi? Di sini Anda bisa menyusun tarif sendiri, melihat dampaknya ke setiap kelompok penghasilan, lalu membandingkannya dengan tarif buatan AI.

**[Susun tarif Anda](https://william88-coder.github.io/menteri-pajak/)**

![Barisan warga dan lima penggeser tarif](assets/demo.jpg)

*In English: an interactive tax policy simulator. Citizens respond to income tax brackets by working less, revenue is paid back as cash, and a small NumPy neural network, trained only by trial against the simulator, proposes the schedule that maximises social welfare. Its top rate lands close to the Saez (2001) formula it was never shown.*

## Kegunaannya

- **Belajar kebijakan publik.** Melihat tarik-ulur antara pemerataan dan besarnya ekonomi.
- **Membandingkan kebijakan.** Tarif Anda, tarif AI, tarif yang mirip PPh, dan tanpa pajak dalam satu tabel.
- **Mencoba penghasilan sendiri.** Perkiraan sederhana, dihitung di browser dan tidak dikirim ke mana pun.

## Hasil

Diuji di 200 ekonomi acak yang tidak dipakai saat latihan. Nilai 100% adalah manfaat terbesar yang ditemukan, dan 0% berarti sama dengan tanpa pajak.

| Cara menentukan tarif | Median | 5% terburuk |
|---|---:|---:|
| Mirip tarif PPh | 24,0% | 13,3% |
| Satu tarif terbaik untuk semua lapisan | 99,6% | 94,3% |
| **Jaringan saraf** | **99,99%** | **99,9%** |
| Pencarian langsung untuk setiap ekonomi | 100% | 100% |

- **Cocok dengan teori.** Tarif puncak dari jaringan rata-rata 57,5%. Rumus Saez memberi 56,8%, dengan selisih rata-rata 1,2 poin persen.
- **Satu tarif saja sudah hampir sebaik lima lapisan** di ekonomi buatan ini, karena bantuan tunai yang mengerjakan sebagian besar pemerataan.
- **Angka PPh jangan dibaca sebagai rapor PPh.** Di model ini satu-satunya guna pajak adalah bantuan tunai, sedangkan PPh sungguhan membiayai banyak hal lain.

## Cara kerja

1. **Warga.** Setiap warga menimbang uang yang dibawa pulang dan lelahnya bekerja, lalu memilih penghasilan terbaiknya. Pilihannya dihitung pasti, bukan ditebak.
2. **Skor.** Kesejahteraan setara (indeks Atkinson), dengan bobot untuk warga miskin yang bisa diatur.
3. **Jaringan.** Tiga ciri ekonomi masuk, lima tarif keluar. Tidak ada contoh jawaban: jaringan mengusulkan tarif, simulasi memberi skor, dan perubahan skor dirambatkan mundur ke bobot jaringan. Semuanya ditulis dengan NumPy.
4. **Pemeriksaan.** Tes membandingkan pilihan warga dengan pencarian menyeluruh, puncak kurva Laffer dengan rumusnya, dan gradien jaringan dengan hitungan numerik.

## Jalankan sendiri

```bash
pip install -r requirements.txt
python latih.py                      # sekitar 40 detik, memakai 3 proses
python -m pytest
python -m http.server -d docs        # demo di http://localhost:8000
```

## Data

Tidak ada data yang diunduh. Penduduknya buatan: penghasilan mengikuti sebaran lognormal dengan median Rp3 juta sebulan, dan 5% teratas mengikuti sebaran Pareto. Batas lapisan dan tarif "mirip PPh" mengikuti UU HPP 2021 untuk pekerja lajang, dengan lapisan 35% digabung ke 30%.

## Batasan

- Bukan alat untuk menetapkan pajak sungguhan atau mengisi SPT. PPN, sektor informal, penghindaran pajak, dan belanja negara tidak dihitung.
- Hasilnya sangat tergantung seberapa kuat warga bereaksi terhadap pajak. Karena itu angkanya bisa digeser.
- Kalau hanya total penghasilan yang penting, jawaban teorinya adalah tarif 0%. Jaringan masih memasang 4–8%.

## Rujukan

- Saez, E. (2001). *Using Elasticities to Derive Optimal Income Tax Rates*. Review of Economic Studies.
- Pen, J. (1971). *Income Distribution*. Asal gagasan barisan warga setinggi penghasilannya.
