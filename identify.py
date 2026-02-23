import cv2
import os
import numpy as np
import tkinter as tk
import tkinter.font as font
from tkinter import simpledialog, messagebox


def collect_data():
    name = input("Enter name of person: ")
    ids = input("Enter ID: ")

    cap = cv2.VideoCapture(0)
    filename = "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(filename)

    if not os.path.exists('persons'):
        os.makedirs('persons')

    directions = ['straight', 'right', 'left']
    total_images_per_direction = 15
    image_count = {direction: 0 for direction in directions}

    direction_index = 0

    while True:
        direction = directions[direction_index]
        ret, frm = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.4, 1)

        for x, y, w, h in faces:
            cv2.rectangle(frm, (x, y), (x + w, y + h), (0, 255, 0), 2)
            roi = gray[y:y + h, x:x + w]    #region of intrest

            filename = f"persons/{name}-{direction}-{image_count[direction] + 1}-{ids}.jpg"
            cv2.imwrite(filename, roi)
            image_count[direction] += 1
            cv2.putText(frm, f"Capturing {direction} {image_count[direction]}", (20, 20), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3)
            cv2.imshow("Capturing", roi)

            if image_count[direction] >= total_images_per_direction:
                direction_index += 1
                if direction_index >= len(directions):
                    cv2.destroyAllWindows()
                    cap.release()
                    train()
                    return

        cv2.imshow("Video Feed", frm)

        if cv2.waitKey(1) == 27:
            cv2.destroyAllWindows()
            cap.release()
            break


def train():
    print("Training initiated!")
    recog = cv2.face.LBPHFaceRecognizer_create()

    dataset = 'persons'
    paths = [os.path.join(dataset, im) for im in os.listdir(dataset)]

    faces = []
    ids = []
    for path in paths:
        img = cv2.imread(path, 0)
        faces.append(img)
        labels = path.split('/')[-1].split('-')
        ids.append(int(labels[3].split('.')[0]))

    recog.train(faces, np.array(ids))
    recog.save('model.yml')
    print("Training completed and model saved!")


def identify():
    cap = cv2.VideoCapture(0)
    filename = "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(filename)

    recog = cv2.face.LBPHFaceRecognizer_create() #Creates an LBPH face recognizer object and loads the trained model from model.yml
    recog.read('model.yml')

    paths = [os.path.join("persons", im) for im in os.listdir("persons")]
    labelslist = {path.split('/')[-1].split('-')[3].split('.')[0]: path.split('/')[-1].split('-')[0] for path in paths}
    known_labels = set(labelslist.keys()) #Retrieves paths to all images in the persons directory and creates a dictionary (labelslist) mapping IDs to names. The known_labels set contains all the IDs.

    print("Starting identification...")

    while True:
        ret, frm = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.3, 2)

        for x, y, w, h in faces:
            cv2.rectangle(frm, (x, y), (x + w, y + h), (0, 255, 0), 2)
            roi = gray[y:y + h, x:x + w]

            label, _ = recog.predict(roi)
            label_str = str(label)

            if label_str in known_labels:
                cv2.putText(frm, f"{labelslist[label_str]}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                cv2.putText(frm, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Identification", frm)

        if cv2.waitKey(1) == 27:
            cv2.destroyAllWindows()
            cap.release()
            break


def delete_images():
    # Prompt user to enter the person's name and ID
    person_name = simpledialog.askstring("Delete Images", "Enter the name of the person:")
    user_id = simpledialog.askstring("Delete Images", "Enter the ID of the person:")

    if not person_name or not user_id:
        messagebox.showinfo("Delete Images", "Person name or ID not provided.")
        return

    # Directory where images are stored
    directory = 'persons'

    # Construct file pattern to delete
    pattern = f"{person_name}-"

    files_deleted = 0
    try:
        for file in os.listdir(directory):
            if file.startswith(pattern) and f"-{user_id}." in file and file.endswith(".jpg"):
                os.remove(os.path.join(directory, file))
                files_deleted += 1

        if files_deleted > 0:
            messagebox.showinfo("Delete Images",
                                f"Deleted {files_deleted} image(s) for {person_name} with ID {user_id}.")
        else:
            messagebox.showinfo("Delete Images", "No matching images found.")
    except Exception as e:
        messagebox.showerror("Delete Images", f"Error deleting images: {str(e)}")


def maincall():
    root = tk.Tk()
    root.geometry("480x150")
    root.title("Face Recognition")

    label = tk.Label(root, text="Select an option:")
    label.grid(row=0, columnspan=2)
    label_font = font.Font(size=35, weight='bold', family='Helvetica')
    label['font'] = label_font

    btn_font = font.Font(size=25)

    button1 = tk.Button(root, text="Add Member", command=collect_data, height=2, width=20)
    button1.grid(row=1, column=0, pady=(10, 10), padx=(5, 5))
    button1['font'] = btn_font

    button2 = tk.Button(root, text="Start Identification", command=identify, height=2, width=20)
    button2.grid(row=1, column=1, pady=(10, 10), padx=(5, 5))
    button2['font'] = btn_font

    button3 = tk.Button(root, text="Delete Images", command=delete_images, height=2, width=20)
    button3.grid(row=2, columnspan=2, pady=(10, 10), padx=(5, 5))
    button3['font'] = btn_font

    root.mainloop()


if __name__ == "__main__":
    maincall()
