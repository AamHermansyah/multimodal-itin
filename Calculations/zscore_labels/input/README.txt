INSTRUKSI INPUT — calculate_zscore_labels.py
=============================================

Edit file texts.txt di folder ini dengan teks refleksi anak yang ingin dihitung.

Format: satu teks per baris, dipisahkan dengan baris baru (\n)

Contoh isi texts.txt:
  I drew my family because I love them so much
  I am crying because my friend left me alone
  We played together in the park under the sun

Catatan:
- Tidak perlu tanda kutip di sekitar teks.
- Baris kosong akan diabaikan secara otomatis.
- Teks sebaiknya dalam Bahasa Inggris (sesuai dataset EmoBank yang digunakan VA Regressor).

Setelah mengedit texts.txt, jalankan script dari direktori Calculations/zscore_labels/:
  python calculate_zscore_labels.py

Output akan tersimpan di folder output/.
