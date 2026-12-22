# Multilevel Otsu dengan DP dan TPE

Proyek ini mencari **lima ambang untuk membagi citra menjadi enam kelas intensitas**. Kanal merah, hijau, biru, dan grayscale dianalisis secara terpisah. Gambar contoh [Coki.jpg](data/input/Coki.jpg) sudah tersedia di repositori.

Kedua metode memaksimalkan variansi antarkelas Otsu. **Dynamic Programming (DP)** menghitung solusi optimal sebagai acuan. **Tree-structured Parzen Estimator (TPE)** menggunakan hasil percobaan sebelumnya untuk memilih kandidat ambang berikutnya.

## Notebook interaktif

Siapkan Windows 64-bit, Git, dan [uv](https://docs.astral.sh/uv/). Jalankan perintah berikut di PowerShell. Jika proyek sudah ada di komputer, langsung buka foldernya dan jalankan perintah terakhir.

~~~powershell
git clone https://github.com/Versall/Otsu-Thresholding.git
cd Otsu-Thresholding
uv run --locked --no-group gpu marimo run notebooks/otsu.py
~~~

Buka alamat yang muncul di terminal. Tiga tampilan memakai pilihan kanal yang sama.

- **Eksplorasi** menampilkan histogram dan statistik RGB serta grayscale. Geser T1 sampai T5 untuk melihat segmentasi dan membandingkan variansi dengan DP. Nilai awal mengikuti DP. Tombol scikit-image menjalankan perhitungan tambahan yang dapat memakan waktu lama.
- **Animasi** memperlihatkan pencarian DP atau TPE secara langsung.
- **Hasil** menampilkan tabel dan grafik eksperimen yang dipilih. Jika tersedia, laporan memori juga dapat diunduh. Tampilan ini membaca hasil tersimpan, terpisah dari pengaturan ambang manual.
 Pilih **Animasi → Gray → DP**, lalu tekan **Mulai / ulangi**. Amati perubahan histogram dan segmentasi dari dua hingga enam kelas. Setelah itu, pilih **TPE**, tentukan jumlah trial dan seed, lalu tekan tombol yang sama.

- Garis **hijau** menandai ambang terbaik yang menentukan segmentasi.
- Garis **jingga putus-putus** menunjukkan kandidat TPE terbaru saat tampilan diperbarui.
- Pengatur kecepatan mengubah jeda animasi. Histogram tetap dihitung dari seluruh piksel.

Animasi berjalan di CPU dan bisa dibuka sebelum eksperimen. Tekan **Ctrl+C** di terminal untuk menghentikan Marimo.

## Menjalankan eksperimen

Pilih salah satu perangkat. Perintah pertama memeriksa lingkungan, lalu perintah kedua menjalankan pencarian dan membuat laporan.

### CPU dengan NumPy

~~~powershell
uv run --locked --no-group gpu python main.py doctor --device cpu
uv run --locked --no-group gpu python main.py --device cpu --output results/cpu
~~~

### GPU NVIDIA dengan CuPy

Gunakan driver NVIDIA yang mendukung CUDA 12.9. Jika pemeriksaan GPU gagal, program akan berhenti. Gunakan perintah CPU di atas untuk menjalankan eksperimen tanpa CUDA.

~~~powershell
uv run --locked python main.py doctor --device gpu
uv run --locked python main.py --device gpu --output results/gpu
~~~

Jika proses terputus, ulangi perintah dengan folder keluaran yang sama. Program melewati run yang sudah selesai. Gunakan folder baru setelah mengubah kode, gambar, konfigurasi, atau perangkat.

### Pengaturan

Ubah [configs/default.json](configs/default.json) untuk menyesuaikan eksperimen.

| Parameter | Fungsi |
|---|---|
| `image` | Lokasi gambar relatif terhadap akar proyek |
| `budgets` | Jumlah trial untuk setiap pencarian TPE yang dimulai dari awal |
| `seeds` | Daftar seed untuk pengulangan. DP diulang untuk mengukur variasi waktu |
| `startup` | Jumlah trial acak awal, termasuk dalam anggaran trial |
| `candidates` | Jumlah kandidat yang dipertimbangkan pada setiap langkah adaptif |
| `gamma` | Proporsi hasil terbaik untuk membentuk distribusi kandidat yang baik |
| `sigma` | Lebar kernel Gaussian pada model TPE |

## Membaca hasil

Buka **report.html** di folder keluaran. Setiap baris menampilkan ambang dari run yang waktunya paling dekat dengan median kelompoknya. Anggaran 0 menandai DP.

| Berkas atau folder | Isi |
|---|---|
| `summary/summary.csv` | Ringkasan tiap kanal, metode, dan anggaran |
| `summary/runs.csv` | Lima ambang, variansi, waktu, dan FLOPs setiap run |
| `summary/trials.csv` | Kandidat dan skor setiap trial TPE. Skor −1 menandai kelas kosong |
| `figures/` | Histogram dan grafik konvergensi |
| `segmentation/` | Citra hasil pembagian enam kelas |
| `metadata.json` | Konfigurasi dan lingkungan eksekusi |

**Waktu** diukur dari histogram yang sudah tersedia hingga solusi diperoleh. Pembacaan gambar dan pembuatan grafik berada di luar pengukuran. **FLOPs** merupakan estimasi aritmetika array FP64, tanpa pengacakan, operasi integer, dan fungsi eksponensial. **gap_pct** menunjukkan persentase selisih skor terhadap DP. Semakin kecil nilainya, semakin dekat skor TPE dengan optimum.

## Mengukur memori

Jalankan perintah sesuai folder eksperimen yang sudah selesai. Program mengulangi pencarian secara terpisah agar pemantauan memori tidak memengaruhi waktu benchmark.

~~~powershell
# CPU
uv run --locked --no-group gpu python memory.py results/cpu

# GPU
uv run --locked python memory.py results/gpu
~~~

Buka **memory.html** di `results/cpu-memory` atau `results/gpu-memory`. Grafik PNG dan tabel CSV tersedia di folder yang sama.

Alokasi terlacak dan RAM fisik proses (RSS) saling tumpang tindih, jadi jangan menjumlahkan keduanya. Sampel RSS dapat melewatkan puncak singkat. Angka cadangan GPU mencakup cache CuPy.
