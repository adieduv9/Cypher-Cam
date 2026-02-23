import cv2

# Initialize global variables
donel = False
doner = False
x1, y1, x2, y2 = 0, 0, 0, 0

#Mouse Callback Function
def select(event, x, y, flag, param):
    global x1, x2, y1, y2, donel, doner
    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1 = x, y
        donel = True
    elif event == cv2.EVENT_RBUTTONDOWN:
        x2, y2 = x, y
        doner = True
        print(f"Selection completed: Top-left ({x1}, {y1}) Bottom-right ({x2}, {y2})")

def rect_noise():
    global x1, x2, y1, y2, donel, doner

    # Open the webcam
    cap = cv2.VideoCapture(0)

    # Create a window for selecting the region of interest
    cv2.namedWindow("select_region")
    cv2.setMouseCallback("select_region", select)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        cv2.imshow("select_region", frame)

        # Break the loop if the selection is done or 'ESC' is pressed
        if cv2.waitKey(1) == 27 or doner:
            cv2.destroyAllWindows()
            print("Selection process completed.")
            break

    # Ensure that a valid region is selected
    if x1 == x2 or y1 == y2:
        print("Invalid selection. Exiting.")
        cap.release()
        cv2.destroyAllWindows()
        return

    print(f"Monitoring region: Top-left ({x1}, {y1}) Bottom-right ({x2}, {y2})")

    # Initialize a background subtractor for noise detection
    backSub = cv2.createBackgroundSubtractorMOG2()

#Noise Detection Loop
    while True:
        ret1, frame1 = cap.read()
        ret2, frame2 = cap.read()

        if not ret1 or not ret2:
            print("Failed to grab frames")
            break

        # Ensure the coordinates are within the frame boundaries
        if x1 < 0 or y1 < 0 or x2 > frame1.shape[1] or y2 > frame1.shape[0]:
            print("Selected region is out of bounds.")
            break

        # Crop the frames to the selected region
        frame1only = frame1[y1:y2, x1:x2]
        frame2only = frame2[y1:y2, x1:x2]

        # Apply background subtraction to detect changes
        fgMask1 = backSub.apply(frame1only)
        fgMask2 = backSub.apply(frame2only)

        # Compute the absolute difference between the foreground masks
        diff = cv2.absdiff(fgMask2, fgMask1)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # Find contours in the thresholded image
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(max_cnt)
            cv2.rectangle(frame1, (x + x1, y + y1), (x + w + x1, y + h + y1), (0, 255, 0), 2)
            cv2.putText(frame1, "NOISE", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
        else:
            cv2.putText(frame1, "NO NOISE", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)

        # Draw the selected region rectangle
        cv2.rectangle(frame1, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imshow("Noise Detection", frame1)

        # Break the loop if 'ESC' is pressed
        if cv2.waitKey(1) == 27:
            print("Exiting.")
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__": #Ensures that the rect_noise function is only executed when the script is run directly
    rect_noise() #Calls the rect_noise function to start the noise detection process.
