import cv2
import numpy as np

class CEDPreprocessor:
    def __init__(self, low_threshold=50, high_threshold=150):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def preprocess(self, image):
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = image.astype(np.uint8)

        edges = cv2.Canny(
            image,
            self.low_threshold,
            self.high_threshold
        )

        coords = cv2.findNonZero(edges)

        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            image = image[y:y+h, x:x+w]

        image = cv2.resize(image, (224, 224))

        return image