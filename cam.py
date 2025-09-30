import cv2
import numpy as np

cap = cv2.VideoCapture("rtsp://admin:cibiru321@169.254.112.212:554/Streaming/Channels/001")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Tidak dapat membaca frame dari kamera.")
        break

    cv2.imshow("Webcam RTSP", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()