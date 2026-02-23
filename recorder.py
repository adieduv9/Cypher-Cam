import cv2
import datetime
from config import RECORDINGS_DIR

class Recorder:
    def __init__(self):
        self.out = None
    
    def start_recording(self, frame):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{RECORDINGS_DIR}motion_{timestamp}.avi"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = cv2.VideoWriter(filename, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
        self.out.write(frame)
        return filename
    
    def record_frame(self, frame):
        if self.out:
            self.out.write(frame)
    
    def stop(self):
        if self.out:
            self.out.release()
            self.out = None