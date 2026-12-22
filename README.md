# Multilevel Otsu

Proyek ini mencari lima ambang untuk kanal merah, hijau, biru dan grayscale. DP menghitung solusi optimal. TPE mencari pendekatannya dengan jumlah percobaan yang diatur di configs/default.json.

## Menjalankan proyek

Buka PowerShell di folder proyek. Pilih salah satu perintah berikut. uv akan menyiapkan dependensinya.

CPU tanpa CUDA

~~~powershell
uv run --no-group gpu python main.py --device cpu --output results/cpu
~~~

GPU NVIDIA

~~~powershell
uv run python main.py --output results/gpu
~~~

Gunakan folder yang sama untuk melanjutkan proses yang terputus. Pilih folder baru setelah mengganti konfigurasi, kode, gambar atau perangkat.

## Membaca hasil

Buka report.html di folder keluaran. Folder summary berisi tabel ringkasan, seluruh run dan riwayat trial. Folder figures berisi grafik, sedangkan segmentation berisi gambar enam kelas.

Waktu dihitung dari histogram sampai lima ambang diperoleh. FLOPs adalah estimasi operasi aritmetika array FP64. Hitungan tidak mencakup pengacakan, operasi integer dan fungsi eksponensial. Kolom gap_pct menunjukkan selisih relatif variansi terhadap DP.

## Memori

Jalankan pengukuran terpisah agar pencatatan memori tidak memengaruhi waktu eksperimen.

~~~powershell
uv run --no-group gpu python memory.py results/cpu
~~~

Untuk GPU gunakan uv run python memory.py results/gpu. Buka memory.html di folder berakhiran -memory. Alokasi terlacak dan RAM proses (RSS) saling tumpang tindih. Sampel RSS dapat melewatkan puncak singkat. Cadangan GPU mencakup cache CuPy.

## Notebook

~~~powershell
uv run --no-group gpu marimo run notebooks/dashboard.py
uv run --no-group gpu marimo edit notebooks/exploration.py
~~~

## Animasi langsung

~~~powershell
uv run --no-group gpu marimo run notebooks/animasi.py
~~~

Pilih kanal dan metode lalu tekan Mulai / ulangi. DP memperlihatkan solusi dua sampai enam kelas. TPE menampilkan kandidat terbaru dan ambang terbaik secara berkala. Trial dan seed berlaku untuk TPE. Semua piksel dipakai untuk menghitung histogram. Hanya pratinjau yang diperkecil. Animasi memakai CPU dan jeda visual sehingga durasinya tidak digunakan sebagai waktu benchmark.

Dokumentasi Marimo [pembaruan keluaran sel](https://docs.marimo.io/api/outputs/).
