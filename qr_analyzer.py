
import cv2
import numpy as np


def decode_qr(image_bytes):
    try:
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            return {
                "status": "error",
                "message": "Invalid image file."
            }

        detector = cv2.QRCodeDetector()
        decoded_text, points, _ = detector.detectAndDecode(image)

        if not decoded_text:
            return {
                "status": "error",
                "message": "No readable QR code found in this image."
            }

        return {
            "status": "success",
            "decoded_data": decoded_text,
            "message": "QR code successfully scanned."
        }

    except Exception:
        return {
            "status": "error",
            "message": "Unable to process this QR image."
        }
