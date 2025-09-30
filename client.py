import cv2
import requests
import numpy as np

# Ganti dengan alamat IP LOKAL dari komputer server Anda
SERVER_URL = "https://a803dc7420bc.ngrok-free.app/detect/" 

# Inisialisasi webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Tidak dapat membuka kamera.")
    exit()

while True:
    # Ambil satu frame dari kamera
    ret, frame = cap.read()
    if not ret:
        print("Error: Tidak dapat membaca frame dari kamera.")
        break
        
    # Ubah format gambar dari BGR (OpenCV) ke RGB
    # small_frame = cv2.resize(frame, (640, 480))
    
    _, img_encoded = cv2.imencode(".jpg", frame)
    try:
        # Kirim frame ke server sebagai file
        files = {'image': ('frame.jpg', img_encoded.tobytes(), 'image/jpeg')}
        response = requests.post(SERVER_URL, files=files, timeout=5) # Timeout 5 detik
        
        # Periksa apakah permintaan berhasil
        if response.status_code == 200:
            data = response.json()
            detections = data.get("detections", [])
            
            # Gambar bounding box pada frame asli
            for det in detections:
                box = det['bounding_box']
                x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
                label = f"{det['class_name']}: {det['confidence']}"
                
                # Gambar kotak
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Tulis label di atas kotak
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            print(f"Server merespons dengan status: {response.status_code}")

    except requests.exceptions.RequestException as e:
        print(f"Error saat menghubungi server: {e}")

    # Tampilkan frame yang sudah diberi anotasi
    cv2.imshow("YOLOv8 Real-Time Client", frame)
    
    # Hentikan loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan kamera dan tutup semua jendela
cap.release()
cv2.destroyAllWindows()