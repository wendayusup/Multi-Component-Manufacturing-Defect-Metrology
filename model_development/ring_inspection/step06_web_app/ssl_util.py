"""
SSL UTILITY FOR LOCAL INDUSTRIAL WEB INSPECTION
------------------------------------------------
Automatically generates and loads self-signed TLS certificates for local HTTPS.
Enables camera access (WebRTC getUserMedia) across mobile phones and external devices.
"""

from pathlib import Path                                              # Pengelola path folder/file sertifikat
import datetime                                                       # Modul tanggal untuk masa berlaku sertifikat
import socket                                                         # Modul soket untuk mendeteksi IP lokal LAN


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)          # Buat soket UDP sementara (tanpa kirim paket)
        s.connect(("8.8.8.8", 80))                                    # Arahkan ke DNS publik untuk membaca rute IP lokal
        ip = s.getsockname()[0]                                       # Ambil alamat IP LAN antarmuka aktif
        s.close()                                                     # Tutup soket sementara
        return ip                                                     # Kembalikan alamat IP LAN (misal 192.168.x.x)
    except Exception:                                                 # Jika tidak ada koneksi jaringan sama sekali
        return "127.0.0.1"                                            # Fallback ke localhost loopback


def get_or_create_ssl_cert(cert_dir=None):
    """
    Ensures a valid self-signed certificate and private key exist for localhost & local IP.
    Returns (cert_path, key_path) or None if cryptography is unavailable.
    """
    if cert_dir is None:                                              # Jika folder sertifikat tidak ditentukan pemanggil
        cert_dir = Path(__file__).resolve().parent / "certs"          # Simpan di step06_web_app/certs
    else:                                                             # Jika folder ditentukan secara manual
        cert_dir = Path(cert_dir)                                     # Konversi ke objek Path

    cert_dir.mkdir(parents=True, exist_ok=True)                       # Buat folder certs jika belum tersedia
    cert_path = cert_dir / "cert.pem"                                 # Lokasi file sertifikat publik X.509
    key_path = cert_dir / "key.pem"                                   # Lokasi file private key RSA

    if cert_path.exists() and key_path.exists():                      # Jika kedua file sertifikat sudah ada
        return str(cert_path), str(key_path)                          # Langsung kembalikan tanpa membuat ulang

    try:
        from cryptography import x509                                 # Modul pembuat sertifikat X.509
        from cryptography.x509.oid import NameOID                     # Konstanta atribut identitas sertifikat
        from cryptography.hazmat.primitives import hashes, serialization  # Utilitas hash SHA-256 & ekspor PEM
        from cryptography.hazmat.primitives.asymmetric import rsa     # Generator pasangan kunci RSA
        import ipaddress                                              # Parser alamat IPv4 untuk SubjectAltName

        # Generate RSA private key
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)  # Buat kunci privat RSA 2048-bit

        local_ip = get_local_ip()                                     # Dapatkan IP LAN saat ini untuk didaftarkan di SAN

        # Subject & Issuer
        subject = issuer = x509.Name([                                # Identitas pemilik & penerbit (self-signed)
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Politeknik Manufaktur Bandung"),
            x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
        ])

        # SANs: localhost, 127.0.0.1, and local IP
        san_list = [                                                  # Daftar domain/IP yang diizinkan oleh sertifikat
            x509.DNSName("localhost"),                                # Izinkan akses via https://localhost
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),       # Izinkan akses via https://127.0.0.1
        ]
        try:
            san_list.append(x509.IPAddress(ipaddress.IPv4Address(local_ip)))  # Daftarkan juga IP LAN lokal
        except Exception:                                             # Abaikan jika format IP gagal di-parse
            pass

        now = datetime.datetime.now(datetime.timezone.utc)            # Waktu UTC saat ini sebagai awal masa berlaku
        cert = (                                                      # Bangun dan tandatangani sertifikat X.509
            x509.CertificateBuilder()
            .subject_name(subject)                                    # Pasang identitas subjek
            .issuer_name(issuer)                                      # Pasang identitas penerbit
            .public_key(key.public_key())                             # Sematkan kunci publik dari kunci RSA
            .serial_number(x509.random_serial_number())               # Beri nomor seri acak unik
            .not_valid_before(now)                                    # Mulai berlaku sekarang
            .not_valid_after(now + datetime.timedelta(days=365))      # Berlaku selama 365 hari ke depan
            .add_extension(x509.SubjectAlternativeName(san_list), critical=False)  # Tambahkan daftar SAN
            .sign(key, hashes.SHA256())                               # Tandatangani sendiri dengan SHA-256
        )

        # Write key
        with open(key_path, "wb") as f:                               # Simpan private key dalam format PEM
            f.write(
                key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            )

        # Write cert
        with open(cert_path, "wb") as f:                              # Simpan sertifikat publik dalam format PEM
            f.write(cert.public_bytes(serialization.Encoding.PEM))

        print(f"[INFO] SSL Certificate auto-generated at: {cert_dir}")
        return str(cert_path), str(key_path)                          # Kembalikan path sertifikat & private key

    except Exception as e:                                            # Jika library cryptography tidak terpasang/error
        print(f"[WARN] Could not auto-generate SSL certificate: {e}")
        return None                                                   # Kembalikan None agar fallback ke HTTP
