from flask import Flask, render_template, Response
from motion_detector import MotionDetector
from face_recognition_module import FaceRecognition
from recorder import Recorder

app = Flask(__name__)

motion_detector = MotionDetector()
face_recognizer = FaceRecognition()
recorder = Recorder()

def generate_frames():
    while True:
        frame, motion = motion_detector.detect()
        if frame is None:
            continue
        
        # Face recognition
        face_locations, names = face_recognizer.recognize_faces(frame)
        for (top, right, bottom, left), name in zip(face_locations, names):
            cv2.rectangle(frame, (left, top), (right, bottom), (0,0,255), 2)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        
        # Start recording on motion
        if motion:
            recorder.record_frame(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)