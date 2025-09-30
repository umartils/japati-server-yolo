import cv2
import requests
import numpy as np
import threading
import time
from queue import Queue

# --- KONFIGURASI ---
# Ganti dengan URL server Anda
SERVER_URL = "https://5852c9ee433a.ngrok-free.app/detect/"

CAM_SOURCE = 0  # Ganti dengan URL RTSP atau path kamera Anda. Gunakan 0 untuk webcam laptop.
# CAM_SOURCE = "rtsp://admin:cibiru321@169.254.112.212:554/Streaming/Channels/001"

# Contoh: (640, 480). Gunakan None untuk ukuran asli.
RESIZE_DIM = (320, 240)

# Atur kualitas kompresi JPEG (0-100). Kualitas lebih rendah = ukuran file lebih kecil & transfer lebih cepat.
JPEG_QUALITY = 65
# --- SELESAI KONFIGURASI ---


# Variabel global untuk komunikasi antar thread
# Queue digunakan untuk mengirim frame dari thread utama ke thread pengirim secara aman (thread-safe)
frame_queue = Queue(maxsize=1) 
latest_detections = []
detections_lock = threading.Lock() # Lock untuk memastikan data deteksi tidak rusak saat diakses bersamaan

def video_sender():
    """
    Fungsi ini berjalan di thread terpisah.
    Tugasnya adalah mengambil frame dari queue, memproses, dan mengirimkannya ke server.
    """
    global latest_detections
    while True:
        # Mengambil frame dari queue. Proses ini akan menunggu sampai ada frame yang tersedia.
        frame = frame_queue.get()
        if frame is None:  # Jika menerima 'None', itu adalah sinyal untuk berhenti
            break

        # 1. Ubah ukuran frame jika RESIZE_DIM diatur
        if RESIZE_DIM:
            frame_to_send = cv2.resize(frame, RESIZE_DIM)
        else:
            frame_to_send = frame

        # 2. Encode frame ke format JPG dengan kualitas yang sudah ditentukan
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        _, img_encoded = cv2.imencode(".jpg", frame_to_send, encode_param)

        try:
            # 3. Kirim frame ke server
            files = {'image': ('frame.jpg', img_encoded.tobytes(), 'image/jpeg')}
            response = requests.post(SERVER_URL, files=files, timeout=2) # Timeout 2 detik

            if response.status_code == 200:
                data = response.json()
                detections = data.get("detections", [])

                # PENTING: Sesuaikan kembali koordinat bounding box ke ukuran frame asli
                # Server memberikan koordinat berdasarkan gambar kecil yang kita kirim.
                (h_orig, w_orig) = frame.shape[:2]
                (h_sent, w_sent) = frame_to_send.shape[:2]

                scaled_detections = []
                for det in detections:
                    box = det['bounding_box']
                    # Lakukan penskalaan
                    box['x1'] = int(box['x1'] * w_orig / w_sent)
                    box['y1'] = int(box['y1'] * h_orig / h_sent)
                    box['x2'] = int(box['x2'] * w_orig / w_sent)
                    box['y2'] = int(box['y2'] * h_orig / h_sent)
                    scaled_detections.append(det)

                # Update data deteksi terbaru secara thread-safe
                with detections_lock:
                    latest_detections = scaled_detections
            else:
                print(f"Server merespons dengan status: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"Error saat menghubungi server: {e}")
        finally:
            # Memberi tahu queue bahwa tugas untuk item ini sudah selesai
            frame_queue.task_done()

def main():
    """
    Fungsi utama untuk menangkap frame dari kamera dan menampilkan hasilnya.
    """
    # Inisialisasi webcam
    # cap = cv2.VideoCapture("rtsp://admin:cibiru321@169.254.112.212:554/Streaming/Channels/001")
    cap = cv2.VideoCapture(CAM_SOURCE) # Ganti ke 0 jika menggunakan webcam laptop

    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera.")
        return

    # Mulai thread pengirim video
    sender_thread = threading.Thread(target=video_sender, daemon=True)
    sender_thread.start()

    print("Client berjalan. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Tidak dapat membaca frame dari kamera.")
            break

        # Letakkan frame terbaru ke dalam queue jika queue sedang kosong.
        # Ini akan otomatis membatasi frame rate pengiriman ke server sesuai kecepatan proses server.
        if frame_queue.empty():
            frame_queue.put(frame)

        # Ambil data deteksi terbaru (jika ada) dan gambar bounding box
        with detections_lock:
            # Buat salinan agar data tidak berubah saat kita sedang menggambar
            current_detections = list(latest_detections)

        for det in current_detections:
            box = det['bounding_box']
            x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
            label = f"{det['class_name']}:"

            # Gambar kotak
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Tulis label
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Tampilkan frame yang sudah diberi anotasi
        cv2.imshow("Optimized YOLOv8 Client", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Proses pembersihan saat keluar
    print("Menutup aplikasi...")
    frame_queue.put(None)      # Kirim sinyal berhenti ke thread pengirim
    sender_thread.join(timeout=2) # Tunggu thread selesai (maksimal 2 detik)
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()