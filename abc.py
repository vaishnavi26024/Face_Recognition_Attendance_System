import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime


path = 'Training_images'
images = []
classNames = []


myList = os.listdir(path)
print(f"Files in training folder: {myList}")


for cl in myList:
    if cl.lower().endswith(('.png', '.jpg', '.jpeg')):  
        print(f"Loading image: {path}/{cl}")
        curImg = cv2.imread(f'{path}/{cl}')
        if curImg is not None:
            images.append(curImg)
            classNames.append(os.path.splitext(cl)[0])
        else:
            print(f"Warning: Failed to load image {cl}")
    else:
        print(f"Skipping non-image file: {cl}")

print(f"Class names loaded: {classNames}")



def findEncodings(images):
    encodeList = []
    for img in images:
        if img is not None:  
            
            try:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encode = face_recognition.face_encodings(img_rgb)
                if encode:  
                    encodeList.append(encode[0])
            except Exception as e:
                print(f"Error encoding image: {e}")
        else:
            print("Skipped an empty image during encoding.")
    return encodeList


def markAttendance(name):
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = [line.split(',')[0] for line in myDataList]  
        if name not in nameList:  
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')


encodeListKnown = findEncodings(images)
print('Encoding Complete')

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()  
    if not success:
        print("Failed to capture image from webcam. Exiting...")
        break

    # Resize and convert the image to RGB
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    
    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()  

            
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4  
         
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            # Mark attendance
            markAttendance(name)

    # Display the frame with face recognition
    cv2.imshow('Webcam', img)

   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()  
cv2.destroyAllWindows()  # Close all OpenCV windows