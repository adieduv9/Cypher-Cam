import cv2
import numpy as np
from config import CAMERA_INDEX, MOTION_MIN_AREA, BG_HISTORY

class MotionDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=BG_HISTORY, varThreshold=50)
    
    def detect(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, False
        
        fg_mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(fg_mask, 244, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        for c in contours:
            if cv2.contourArea(c) > MOTION_MIN_AREA:
                motion_detected = True
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        return frame, motion_detected
    
    def release(self):
        self.cap.release()