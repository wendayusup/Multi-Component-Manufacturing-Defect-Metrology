"""
QUICK LAUNCHER: STAGE 6 WEB INSPECTION DASHBOARD
------------------------------------------------
Launches the Flask web server for industrial bearing defect inspection.
"""

import sys                                                            # Modul sistem untuk membaca argumen CLI (sys.argv)
import socket                                                         # Modul jaringan standar
from step06_web_app.app import app                                    # Impor instance aplikasi Flask dari modul app
from step06_web_app.ssl_util import get_or_create_ssl_cert, get_local_ip  # Impor utilitas SSL & pencari IP lokal

if __name__ == "__main__":                                            # Jalankan hanya saat file dieksekusi langsung
    use_https = "--https" in sys.argv                                 # Cek apakah user menyertakan flag --https
    local_ip = get_local_ip()                                         # Ambil alamat IP LAN komputer ini di Wi-Fi

    ssl_context = None                                                # Default tanpa sertifikat SSL (mode HTTP)
    protocol = "http"                                                 # Default protokol URL adalah HTTP

    if use_https:                                                     # Jika mode HTTPS diaktifkan
        certs = get_or_create_ssl_cert()                              # Buat atau muat pasangan file cert.pem & key.pem
        if certs:                                                     # Jika sertifikat berhasil disiapkan
            ssl_context = certs                                       # Simpan tuple (cert_path, key_path) ke ssl_context
            protocol = "https"                                        # Ubah protokol ke HTTPS
        else:                                                         # Jika pembuatan sertifikat gagal
            print("[WARN] SSL certificate could not be created. Falling back to HTTP.")

    print("\n" + "=" * 68)
    print("      BEARING DEFECT INSPECTION WEB APPLICATION RUNNING")
    print("=" * 68)
    if use_https:                                                     # Tampilkan petunjuk URL HTTPS untuk laptop & HP
        print("   Mode: [HTTPS - SECURE FOR MOBILE CAMERAS]")
        print(f"   💻 Laptop Browser:    https://localhost:5000")
        print(f"   📱 Mobile (Same Wi-Fi): https://{local_ip}:5000")
        print("   (Di browser HP klik 'Advanced' -> 'Proceed' untuk izinkan kamera)")
    else:                                                             # Tampilkan petunjuk URL HTTP standar
        print("   Mode: [HTTP - STANDARD LOCAL]")
        print("   💻 Laptop Browser:    http://localhost:5000")
        print(f"   📱 Mobile (Same Wi-Fi): http://{local_ip}:5000")
        print("\n   💡 TIPS AKSES KAMERA HP:")
        print("      Jalankan dengan flag HTTPS agar browser HP langsung izinkan kamera:")
        print("      python run_web_app.py --https")
    print("=" * 68)
    print("   Press CTRL+C in terminal to stop server.\n")

    if ssl_context:                                                   # Jalankan server Flask dengan TLS/HTTPS
        app.run(host="0.0.0.0", port=5000, debug=False, ssl_context=ssl_context)
    else:                                                             # Jalankan server Flask dalam mode HTTP standar
        app.run(host="0.0.0.0", port=5000, debug=False)
