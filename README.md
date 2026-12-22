# Multilevel Otsu CPU dan GPU — DP dan TPE manual

Eksperimen UAS Sistem Kontrol Robotika Lanjut. Satu citra, empat histogram 256 tingkat, lima ambang integer per kanal dan enam kelas. TPE di sini adalah implementasi Parzen diskrit manual, tanpa Optuna. Tidak ada model neural yang perlu dilatih.

## Mulai cepat

Gunakan nama output baru jika hasil sebelumnya dibuat dengan kode berbeda.

~~~powershell
uv run --no-group gpu python main.py --device cpu --output results/cpu-baru
uv run --no-group gpu python memory.py results/cpu-baru
~~~

Untuk GPU jalankan uv run python main.py. Aksi bawaan adalah all. Perintah export merupakan alias analyze.

## CPU tanpa CUDA

Gunakan Windows x64 dan uv, lalu jalankan dari akar repositori di PowerShell.

~~~powershell
uv sync --locked --no-group gpu
uv run --locked --no-group gpu python main.py doctor --device cpu
uv run --locked --no-group gpu python main.py all --device cpu --config configs/smoke.json
uv run --locked --no-group gpu python main.py all --device cpu
uv run --locked --no-group gpu marimo run notebooks/dashboard.py
~~~

Opsi uv --no-group gpu melewati instalasi paket CUDA. Opsi program --device cpu memilih NumPy untuk seluruh perhitungan. Jika sudah memasang dependensi GPU, cukup tambahkan --device cpu pada perintah Python. Gunakan opsi perangkat yang sama untuk prepare, benchmark, analyze dan export. Hasil CPU memakai folder results/smoke-cpu dan results/default-cpu. Bila memakai --output, pilih folder berbeda untuk setiap perangkat. Seed sama tidak menjamin urutan sampel identik antara NumPy dan CuPy.

## GPU (default)

Gunakan Windows x64, driver NVIDIA yang mendukung CUDA 12.9, Git dan uv. Instalasi pertama memerlukan internet serta ruang beberapa GB untuk paket CUDA. CuPy CUDA 12.x dengan ekstra ctk membawa pustaka CUDA melalui uv. Lihat [petunjuk CuPy](https://docs.cupy.dev/en/stable/install.html). Gunakan PowerShell dari akar clone.

~~~powershell
nvidia-smi
uv sync --locked
uv run --locked python main.py doctor
uv run --locked python main.py all --config configs/smoke.json
uv run --locked python main.py all
uv run --locked marimo run notebooks/dashboard.py
~~~

Periksa nama GPU dari doctor. Jika CUDA gagal, perbaiki driver sebelum melanjutkan. Program memakai perangkat CUDA pertama dan tidak berpindah otomatis ke CPU. Untuk memilih GPU tertentu gunakan variabel CUDA_VISIBLE_DEVICES sebelum memulai. Smoke menghasilkan 12 run dan 220 trial di results/smoke, terpisah dari data utama. Jalankan benchmark penuh saat PC terhubung listrik, mode daya stabil, tanpa aplikasi berat lain. Jangan buka dua benchmark pada folder yang sama.

Untuk menjalankan tiap tahap secara terpisah gunakan perintah berikut sebagai pengganti all.

~~~powershell
uv run --locked python main.py prepare
uv run --locked python main.py benchmark
uv run --locked python main.py analyze

~~~

Benchmark dan analyze menyiapkan histogram secara otomatis. Jalankan lagi perintah yang sama untuk melanjutkan. Setiap JSON selesai ditulis secara atomik. Jika terputus di tengah satu run, hanya run itu yang perlu diulang bersama sisa antrean. Jika mengubah konfigurasi, lingkungan, gambar atau kode, pilih nama baru, misalnya --output results/ulang01. Gunakan opsi yang sama pada setiap tahap. Untuk gambar lain salin configs/default.json dengan nama baru dan ubah image. Jalur relatif terhadap akar proyek. Gunakan hasil di bawah results agar dashboard menemukannya.

## Hasil

- results/default/report.html dapat dibuka offline.
- raw berisi satu JSON per run dengan kandidat dan skor, termasuk kandidat tidak valid bernilai -1.
- summary/runs.csv memuat semua run. summary/trials.csv memuat semua percobaan TPE. summary/summary.csv memuat run terdekat median waktu, mean, median, simpangan baku sampel dan rerata selisih. Seed DP menandai nomor pasangan pengulangan saja.
- figures berisi histogram serta kurva median konvergensi. segmentation berisi PNG kelas 0 sampai 5 dengan tingkat 0,51,...,255. Angka 0 pada nama berkas menunjukkan DP.
- metadata.json mencatat konfigurasi, GPU, driver, versi, hash citra dan kode. histograms.json mencatat frekuensi piksel.

## Protokol

Default 4 kanal × 10 pengulangan × (1 DP + 5 anggaran TPE) = 240 run, 76.000 trial TPE. Setiap anggaran 50, 100, 250, 500, 1000 dimulai dari awal. Seed 42–51 dipasangkan antar anggaran sehingga awalan kurva dapat identik. Jangan menganggap anggaran berbeda sebagai sampel independen. Urutan metode dibalik pada pengulangan selang-seling. DP dan TPE dipanaskan sebelum timer. Bentuk array baru bisa tetap menimbulkan overhead alokasi atau kompilasi. Waktu ms adalah waktu dinding termasuk pengendalian Python dan peluncuran kernel, dengan sinkronisasi CUDA sebelum dan sesudah pada mode GPU. Mulai dari histogram hingga solusi siap di perangkat terpilih. Pembacaan citra, histogram, transfer hasil ke host, validasi dan ekspor di luar timer.

Dekode berkas oleh Pillow, pengaturan eksperimen, statistik laporan, grafik dan I/O memakai host. Konversi abu-abu BT.601, histogram, optimasi, validasi numerik dan pembentukan label segmentasi memakai NumPy atau CuPy sesuai perangkat. Decoder JPEG dapat berbeda dari OpenCV. Pengujian unit terpisah memakai NumPy pada data sintetis. Tidak ada perbandingan CPU vs GPU.

### Model dan validasi

Setiap kanal R, G, B, Gray dioptimalkan sendiri. Batas t1 < ... < t5 dalam 0..254. Piksel setara batas masuk kelas bawah. Untuk massa w dan momen pertama s per kelas, maksimalkan J = jumlah(s²/w) − rata-rata global². DP mengoptimalkan tabel semua interval setengah terbuka [a,b) dan menelusuri balik lima titik potong. Kelas kosong tidak sah. Skor setiap solusi diperiksa ulang pada perangkat terpilih memakai masker kelas dan jumlah w(mean_k − mean_global)² dengan toleransi absolut 1e-6. Analyze menolak skor yang melampaui DP di luar toleransi. Gap % = 100 (J_DP − J)/J_DP. Ini mengukur kecocokan dengan objektif, bukan akurasi objek.

TPE memulai dengan 20 usulan acak. Pada langkah berikutnya pisahkan ceil(0,2n) observasi terbaik dan sisanya. Setiap posisi ambang memiliki dua distribusi Parzen dengan kernel Gaussian diskrit dinormalisasi di 0..254, sigma tetap 8 dan satu prior seragam. Ambil 24 vektor dari produk marginal baik dengan inverse CDF. Pilih rasio produk l/g terbesar, kemudian urutkan ambang terpilih sebelum evaluasi. Parameterisasi ini dapat menghasilkan duplikasi. Usulan dengan kelas kosong atau ambang ganda diberi -1 dan tetap masuk riwayat. Tidak ada jaminan optimum. Hitungan berlaku untuk konfigurasi tersebut dan implementasi padat ini.

### FLOPs analitis per run

Satu tambah, kurang, kali atau bagi array FP64 dihitung satu. Kuadrat satu perkalian. Model ini menjumlahkan operasi matematis array, bukan instruksi GPU terukur. Tidak termasuk kontrol Python, konstanta skalar, RNG, integer, sort, perbandingan, transfer, akses memori dan operasi khusus exp. exp_calls dilaporkan terpisah. Reduksi dan prefix sum sepanjang L dimodelkan L−1 penjumlahan, terlepas dari strategi paralel. Jumlah pada CSV adalah prep + objective + search. FLOPs bukan FLOP/s.

- Bersama, prep = 256 normalisasi + 256 momen + 2 × 255 penjumlahan + 1 kuadrat global = 1023.
- DP, objective = 4 × 257² + 1 (dua selisih, kuadrat, pembagian untuk semua pasangan termasuk yang dimasker dan satu koreksi). Search = 5 × 257² penjumlahan transisi.
- TPE, objective = 30N (12 selisih, 6 kuadrat, 6 pembagian, 5 penjumlahan dan 1 koreksi per trial, termasuk percobaan tidak valid).
- TPE, search awal = 4 × 255² + 255 × 254 untuk konstruksi dan normalisasi kernel. Tambahan 255² panggilan exp dicatat terpisah. Setiap trial adaptif menambah 2 × 5 × 255 × (255 + 254 + 2) untuk dua distribusi, 5 × 254 untuk CDF dan 9 × jumlah kandidat untuk rasio produk. Biaya ini bergantung pada implementasi, bukan klaim untuk semua TPE.

## Tes dan GitHub

~~~powershell
uv run --locked python -m unittest discover -s tests -v
~~~

Tes memakai histogram sintetis, enumerasi kecil, pemeriksaan densitas, pengulangan seed dan simulasi ekspor. Uji smoke pada perangkat yang akan dipakai. Untuk tes tanpa CUDA tambahkan --no-group gpu setelah uv run. Gunakan folder ini sebagai akar repositori tersendiri. Sertakan uv.lock dan .python-version. Folder hasil dan .venv diabaikan Git. Coki.jpg termasuk di data/input, pastikan gambar boleh dibagikan sebelum membuat repositori publik.

## Notebook eksplorasi awal

Dari akar uas jalankan `uv run --locked marimo edit notebooks/exploration.py`. Notebook ini membaca data/input/Coki.jpg dan menggunakan scikit-image untuk eksplorasi CPU. Pencarian enam kelas di notebook dapat memerlukan waktu lama. CLI eksperimen GPU tidak menjalankan notebook tersebut. Arsip percobaan lama berada di results/arsip pada komputer asal dan tidak dilacak Git.

## Analisis memori tanpa ZIP

Pengukuran mandiri membaca metadata.json, histograms.json dan summary/runs.csv dari eksperimen lengkap. Gunakan direktori hasil, misalnya results/default-cpu. Semua hasil disimpan langsung tanpa ZIP. Jalankan dari akar proyek.

~~~powershell
uv run --locked --no-group gpu python memory.py results/default-cpu
~~~

Untuk eksperimen GPU yang sudah selesai gunakan perintah berikut.

~~~powershell
uv run --locked python memory.py results/default
~~~

Hasil tersimpan di folder sejajar dengan akhiran -memory, misalnya results/default-cpu-memory. Buka memory.html, grafik memory.png, atau tabel memory_summary.csv dan memory_runs.csv. environment.json memuat konfigurasi sumber dan perangkat pengukuran ulang. Tambahkan --report-only untuk menyusun ulang laporan tanpa mengulang pencarian. Dashboard juga memuat ringkasan jika pengukuran tersedia.

Pengukuran memori diulang dengan histogram, anggaran, perangkat CPU atau GPU dan seed sumber. Waktu ms dan FLOPs disalin dari hasil asli. Ambang dan skor diperiksa terhadap setiap run sumber sebelum tabel final ditulis. Tidak ada pengukuran saat pembuatan histogram atau visualisasi. Gunakan lingkungan yang sama agar hasil dapat direproduksi.

- traced_peak_bytes mengukur puncak alokasi baru yang terlihat oleh tracemalloc termasuk buffer NumPy terdaftar. Sebagian biaya profiler ikut terhitung.
- rss_start_bytes dan rss_sample_peak_bytes mengukur RAM fisik proses via psutil saat awal dan maksimum sampel. Jeda target 1 ms dapat lebih panjang sesuai penjadwalan Windows. rss_delta_bytes adalah selisih keduanya dalam satu run. Nilai nol dapat terjadi akibat penggunaan ulang memori atau durasi singkat.
- gpu_pool_reserved_bytes mengukur total blok yang dicadangkan pool CuPy khusus setelah sinkronisasi, termasuk cache dan tanpa konteks CUDA. Kosong pada CPU. Hindari menyamakan angka ini dengan VRAM aktif.
- Ringkasan mencantumkan median per kelompok dan maksimum alokasi terlacak. Kolom All menggabungkan semua kanal. Metrik RAM tidak dijumlahkan karena tumpang tindih.
