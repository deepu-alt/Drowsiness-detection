import tensorflow as tf
import cv2

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

import tensorflow as tf
print(tf.__version__)

import mediapipe as mp#media pipe detects the human body

from  mediapipe.tasks  import python
from mediapipe.tasks.python import vision
import cv2
import mediapipe as mp

#Creating the model for detectiing face landmarks
Model_path = r"C:\Users\Hp\Downloads\cv work shop\face_landmarker (1).task"
options = python.BaseOptions(model_asset_path=Model_path)
final_options = vision.FaceLandmarkerOptions(base_options=options,running_mode=vision.RunningMode.VIDEO,num_faces=1)
detector =vision.FaceLandmarker.create_from_options(final_options)

import time

def left_eye_aspect_ratio(landmarks):
    p1 = (landmarks[33].x,landmarks[33].y)
    p2 = (landmarks[133].x,landmarks[133].y)
    a = math.dist(p1,p2)

    q1 = (landmarks[160].x,landmarks[160].y)
    q2=  (landmarks[144].x,landmarks[144].y)
    b = math.dist(q1,q2)
    
    r1 = (landmarks[158].x,landmarks[158].y)
    r2=  (landmarks[153].x,landmarks[153].y)
    c= math.dist(r1,r2)
    
    lear = (b+c)/(2*a)
    return lear
    

def right_eye_aspect_ratio(landmarks):
    p1 = (landmarks[33].x,landmarks[33].y)
    p2 = (landmarks[133].x,landmarks[133].y)
    a = math.dist(p1,p2)

    q1 = (landmarks[160].x,landmarks[160].y)
    q2=  (landmarks[144].x,landmarks[144].y)
    b = math.dist(q1,q2)
    
    r1 = (landmarks[158].x,landmarks[158].y)
    r2=  (landmarks[153].x,landmarks[153].y)
    c= math.dist(r1,r2)
    
    lear = (b+c)/(2*a)
    return lear
    

import math

def mouth_aspect_ratio(landmarks):
    p1 = (landmarks[61].x,landmarks[61].y)
    p2 = (landmarks[291].x,landmarks[291].y)
    a = math.dist(p1,p2)

    q1 = (landmarks[81].x,landmarks[81].y)
    q2=  (landmarks[14].x,landmarks[14].y)
    b = math.dist(q1,q2)
    
    r1 = (landmarks[13].x,landmarks[13].y)
    r2=  (landmarks[402].x,landmarks[402].y)
    c= math.dist(r1,r2)

    s1 = (landmarks[311].x,landmarks[311].y)
    s2=  (landmarks[308].x,landmarks[308].y)
    d= math.dist(s1,s2)
    
    mar = (b+c+d)/(2*a)
    return mar


import winsound

video = cv2.VideoCapture(0)


#Configuration for Eye aspect ratio
EAR_THRESHOLD = 0.2
EAR_FRAMES = 30
eye_counter = 0

#Configuration
MAR_THRESHOLD = 0.6
MAR_FRAMES = 30
mouth_counter = 0


while video.isOpened():
    sucess,frame = video.read()
    if not sucess:
        break
    rgb_image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)  #Convering BGR to RGB
    face = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_image)  #Changing into mediapipe supported image
    time_stamp = int(time.time()*1000)
    results= detector.detect_for_video(image=face,timestamp_ms=time_stamp)
    if results.face_landmarks:
        landmarks = results.face_landmarks[0]
        lr =left_eye_aspect_ratio(landmarks)  #Left eye Aspect Ratio
        rr = right_eye_aspect_ratio(landmarks)  #Right eye Aspect Ratio
        avg_ear = (lr+rr)/2  #Balancing both eyes
        mr = mouth_aspect_ratio(landmarks)
        
        if  avg_ear <EAR_THRESHOLD:
            eye_counter = eye_counter+1
        else:
            eye_counter=0

        if mr > MAR_THRESHOLD:
            mouth_counter = mouth_counter+1
        else:
            mouth_counter = 0

        cv2.putText(img = frame,text = f'EAR{round(avg_ear,2)}',
                        org = (30,30),
                        fontFace = cv2.FONT_HERSHEY_DUPLEX,
                        fontScale = 1,
                        color = (0,0,255),
                        thickness = 1
                       )
        cv2.putText(img = frame,text = f'MAR:{round(mr,2)}',
                        org = (180,30),
                        fontFace = cv2.FONT_HERSHEY_DUPLEX,
                        fontScale = 1,
                        color = (0,0,255),
                        thickness = 1
                       )
        if (mouth_counter > MAR_FRAMES)  or (eye_counter > EAR_FRAMES):
            cv2.putText(img = frame,text = 'Drowsiness is detected',
                        org = (200,70),
                        fontFace = cv2.FONT_HERSHEY_DUPLEX,
                        fontScale = 1,
                        color = (0,0,255),
                        thickness = 1
                       )
            winsound.Beep(500,1000)

        
    cv2.imshow('web cam',frame)
    if cv2.waitKey(100) ==  ord('q'):
        break
video.release()
cv2.destroyAllWindows()