"""
TAHAP 2: ARSITEKTUR MODEL PURE CONVOLUTIONAL NEURAL NETWORK (CNN) 512x512
------------------------------------------------------------------------
Implementasi arsitektur 7 tahapan standar CNN murni (tanpa transfer learning):
1. Input Image: Citra Grayscale resolusi tinggi 512x512 (1 kanal).
2. Convolution Layer + Batch Normalization: Ekstraksi fitur mikro baret dan guratan permukaan ring.
3. ReLU Layer: Fungsi aktivasi non-linier f(x) = max(0, x) untuk memutus linieritas.
4. Pooling Layer: Downsampling bertahap menggunakan Max Pooling (2x2) untuk menjaga invarian spasial.
5. Flatten Layer: Mengonversi tensor fitur 3D menjadi vektor 1D terstruktur.
6. Fully Connected (Dense) Layer: Jaringan saraf klasifikasi dengan Dropout (0.4) pencegah overfitting.
7. Output Layer: Logits dipetakan ke probabilitas kelas melalui Softmax (defect_ring vs normal_ring).
"""

import torch                                                          # Framework utama PyTorch untuk operasi tensor & autograd
import torch.nn as nn                                                 # Modul neural network (Conv2d, Linear, BatchNorm, Pool)
import torch.nn.functional as F                                       # Fungsi fungsional PyTorch (seperti F.softmax)


class PureCNN(nn.Module):
    """
    Model Pure CNN untuk klasifikasi permukaan bearing ring resolusi 512x512 piksel.
    Menggunakan 4 blok konvolusi berjenjang + Adaptive Pooling untuk menjaga stabilitas parameter.
    """
    def __init__(self, in_channels=1, num_classes=2):
        super(PureCNN, self).__init__()                               # Inisialisasi kelas induk nn.Module

        # -------------------------------------------------------------
        # BLOK 1: Ekstraksi Fitur Dasar (Tepian, Siluet Ring, Kontras Awal)
        # Input: (B, 1, 512, 512) -> Output: (B, 16, 256, 256)
        # -------------------------------------------------------------
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=3, padding=1)  # Konvolusi 1->16 filter 3x3
        self.bn1   = nn.BatchNorm2d(16)                               # Normalisasi aktivasi 16 kanal agar training stabil
        self.relu1 = nn.ReLU()                                        # Aktivasi non-linier ReLU: max(0, x)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)            # Downsampling 2x2 (ukuran 512x512 -> 256x256)

        # -------------------------------------------------------------
        # BLOK 2: Ekstraksi Fitur Tekstur Menengah (Guratan Bubut, Lengkungan)
        # Input: (B, 16, 256, 256) -> Output: (B, 32, 128, 128)
        # -------------------------------------------------------------
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)  # Konvolusi 16->32 filter 3x3
        self.bn2   = nn.BatchNorm2d(32)                               # Normalisasi aktivasi 32 kanal
        self.relu2 = nn.ReLU()                                        # Aktivasi non-linier ReLU
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)            # Downsampling 2x2 (ukuran 256x256 -> 128x128)

        # -------------------------------------------------------------
        # BLOK 3: Ekstraksi Fitur Kompleks (Pola Baret, Retakan, Goresan)
        # Input: (B, 32, 128, 128) -> Output: (B, 64, 64, 64)
        # -------------------------------------------------------------
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)  # Konvolusi 32->64 filter 3x3
        self.bn3   = nn.BatchNorm2d(64)                               # Normalisasi aktivasi 64 kanal
        self.relu3 = nn.ReLU()                                        # Aktivasi non-linier ReLU
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)            # Downsampling 2x2 (ukuran 128x128 -> 64x64)

        # -------------------------------------------------------------
        # BLOK 4: Ekstraksi Fitur Semantik Tingkat Tinggi
        # Input: (B, 64, 64, 64) -> Output: (B, 64, 32, 32)
        # -------------------------------------------------------------
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)  # Konvolusi 64->64 filter 3x3
        self.bn4   = nn.BatchNorm2d(64)                               # Normalisasi aktivasi 64 kanal
        self.relu4 = nn.ReLU()                                        # Aktivasi non-linier ReLU
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)            # Downsampling 2x2 (ukuran 64x64 -> 32x32)

        # -------------------------------------------------------------
        # Tahap 4 (Lanjutan): Adaptive Pooling untuk Fiksasi Dimensi
        # Menyeragamkan ukuran peta fitur ke (8, 8) agar ukuran vektor dense stabil
        # Output: (B, 64, 8, 8)
        # -------------------------------------------------------------
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))             # Rata-rata adaptif menjadi peta fitur 8x8

        # -------------------------------------------------------------
        # Tahap 5: Flatten Layer
        # Mengubah tensor 3D (64 x 8 x 8 = 4.096 fitur) menjadi vektor 1D
        # -------------------------------------------------------------
        self.flatten = nn.Flatten()                                   # Ratakan (64, 8, 8) -> vektor 1D berdimensi 4.096

        # -------------------------------------------------------------
        # Tahap 6: Fully Connected (Dense) Layer dengan Dropout
        # -------------------------------------------------------------
        self.fc1     = nn.Linear(in_features=64 * 8 * 8, out_features=128)  # Layer dense 4.096 -> 128 neuron
        self.relu_fc = nn.ReLU()                                      # Aktivasi non-linier ReLU untuk layer dense
        self.dropout = nn.Dropout(p=0.4)                              # Matikan 40% neuron acak saat training cegah overfitting

        # -------------------------------------------------------------
        # Tahap 7: Output Classification Layer
        # Menghasilkan skor logits untuk 2 kelas: [defect_ring, normal_ring]
        # -------------------------------------------------------------
        self.fc_out = nn.Linear(in_features=128, out_features=num_classes)  # Layer output 128 -> 2 skor logits kelas

    def forward(self, x):
        """
        Alur forward pass berurutan sesuai bagan tahapan algoritma CNN.
        """
        # Blok Konvolusi 1
        x = self.conv1(x)                                             # Ekstraksi fitur tepian awal
        x = self.bn1(x)                                               # Batch normalization blok 1
        x = self.relu1(x)                                             # Aktivasi ReLU blok 1
        x = self.pool1(x)                                             # Max pooling 2x2 blok 1

        # Blok Konvolusi 2
        x = self.conv2(x)                                             # Ekstraksi fitur tekstur menengah
        x = self.bn2(x)                                               # Batch normalization blok 2
        x = self.relu2(x)                                             # Aktivasi ReLU blok 2
        x = self.pool2(x)                                             # Max pooling 2x2 blok 2

        # Blok Konvolusi 3
        x = self.conv3(x)                                             # Ekstraksi fitur baret & retakan
        x = self.bn3(x)                                               # Batch normalization blok 3
        x = self.relu3(x)                                             # Aktivasi ReLU blok 3
        x = self.pool3(x)                                             # Max pooling 2x2 blok 3

        # Blok Konvolusi 4
        x = self.conv4(x)                                             # Ekstraksi fitur semantik tinggi
        x = self.bn4(x)                                               # Batch normalization blok 4
        x = self.relu4(x)                                             # Aktivasi ReLU blok 4
        x = self.pool4(x)                                             # Max pooling 2x2 blok 4

        # Adaptive Pooling & Flatten
        x = self.adaptive_pool(x)                                     # Fiksasi dimensi peta fitur menjadi (64, 8, 8)
        x = self.flatten(x)                                           # Ubah menjadi vektor 1D (4.096 fitur)

        # Klasifikasi Dense
        x = self.fc1(x)                                               # Proyeksi ke 128 fitur tersembunyi
        x = self.relu_fc(x)                                           # Aktivasi ReLU pada layer dense
        x = self.dropout(x)                                           # Terapkan dropout 0.4 saat mode training

        logits = self.fc_out(x)                                       # Hitung skor logits mentah 2 kelas
        return logits                                                 # Kembalikan logits (belum di-softmax)

    def predict_proba(self, x):
        """
        Mengubah skor logits mentah menjadi distribusi probabilitas [0.0 - 1.0] dengan Softmax.
        """
        logits = self.forward(x)                                      # Jalankan forward pass untuk mendapat logits
        probabilities = F.softmax(logits, dim=1)                      # Konversi logits ke probabilitas (jumlah = 1.0)
        return probabilities                                          # Kembalikan tensor probabilitas tiap kelas


def inspect_architecture():
    """
    Fungsi verifikasi: simulasi forward pass dengan dummy input 512x512
    dan mencetak transformasi dimensi tiap tahap.
    """
    print("=== [TAHAP 2] VERIFIKASI ARSITEKTUR PURE CNN 512x512 ===")
    model = PureCNN(in_channels=1, num_classes=2)                     # Instansiasi model PureCNN (1 kanal, 2 kelas)
    model.eval()                                                      # Set mode evaluasi (nonaktifkan dropout)

    dummy_input = torch.randn(1, 1, 512, 512)                         # Buat tensor acak simulasi 1 citra 512x512
    print(f"0. Citra Masukan (Input)      : {dummy_input.shape}")     # Cetak bentuk input

    x = model.pool1(model.relu1(model.bn1(model.conv1(dummy_input))))  # Lewatkan ke Blok 1
    print(f"1. Setelah Blok Conv1 (16)     : {x.shape}")              # Cetak bentuk output Blok 1

    x = model.pool2(model.relu2(model.bn2(model.conv2(x))))           # Lewatkan ke Blok 2
    print(f"2. Setelah Blok Conv2 (32)     : {x.shape}")              # Cetak bentuk output Blok 2

    x = model.pool3(model.relu3(model.bn3(model.conv3(x))))           # Lewatkan ke Blok 3
    print(f"3. Setelah Blok Conv3 (64)     : {x.shape}")              # Cetak bentuk output Blok 3

    x = model.pool4(model.relu4(model.bn4(model.conv4(x))))           # Lewatkan ke Blok 4
    print(f"4. Setelah Blok Conv4 (64)     : {x.shape}")              # Cetak bentuk output Blok 4

    x = model.adaptive_pool(x)                                        # Lewatkan ke AdaptiveAvgPool2d
    print(f"5. Setelah Adaptive Pool (8x8) : {x.shape}")              # Cetak bentuk output Adaptive Pool

    x = model.flatten(x)                                              # Ratakan menjadi vektor 1D
    print(f"6. Setelah Flatten (Vektor 1D) : {x.shape} (Total: {x.shape[1]} fitur)")

    x = model.dropout(model.relu_fc(model.fc1(x)))                    # Lewatkan ke Dense + Dropout
    print(f"7. Setelah Dense Layer (128)   : {x.shape}")              # Cetak bentuk output Dense

    logits = model.fc_out(x)                                          # Hitung logits akhir
    print(f"8. Output Logits (2 Kelas)     : {logits.shape}")         # Cetak bentuk logits

    probs = F.softmax(logits, dim=1)                                  # Hitung probabilitas Softmax
    print(f"9. Probabilitas Softmax        : {probs.squeeze().tolist()} (Total = {probs.sum().item():.2f})")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Hitung total bobot terlatih
    print(f"\n-> Total Bobot Terlatih        : {total_params:,} parameter")
    print("=== [TAHAP 2] VERIFIKASI SELESAI: Arsitektur Pure CNN 512x512 Siap Dilatih ===")


if __name__ == "__main__":                                            # Jalankan verifikasi hanya jika dieksekusi langsung
    inspect_architecture()                                            # Panggil fungsi inspeksi arsitektur
