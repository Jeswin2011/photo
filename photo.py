import cv2
import time
import mediapipe as mp
import numpy as np
mp_hands=mp.solutions.hands
hands=mp_hands.Hands(max_num_hands=1,min_detection_confidence=0.7)
mp_drawing=mp.solutions.drawing_utils

filters=[None,"GRAYSCALE","NEGATIVE","BLUR","SEPIA"]
current_filter=0

cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR COULD NOT OPEN CAMERA")
    exit()

last_action_time=0
debounce_time=1

def apply_filters(frame,filter_type):
    if filter_type=="GRAYSCALE":
        return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    elif filter_type=="SEPIA":
        sepia_filter=np.arrray([[0.272,0.534,0.131],[0.349,0.686,0.168],[0.393,0.769,0.189]])
        sepia_frame=cv2.transform(frame,sepia_filter)
        sepia_frame=np.clip(sepia_frame,0,255)
        return sepia_frame.astype(np.uint8)
    elif filter_type=="NEGATIVE":
        return cv2.bitwise_not(frame)
    elif filter_type=="BLUR":
        return cv2.GaussianBlur(frame,(15,15),0)
    return frame


while True:
    ret,img=cap.read()
    if not ret:
        print("failed to read imag")
        break

    img=cv2.flip(img,1)
    img_rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    res=hands.process(img_rgb)

    if res.multi_hand_landmarks:
        for hand_landmarks in res.multi_hand_landmarks:
            mp_draw.draw_landmarks(img,hand_landmarks,mp_hands.HAND_CONNECTIONS)

            thumb_tip=hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            Index_tip=hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_TIP]
            middle_tip=hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_TIP]
            ring_tip=hand_landmarks.landmark[mp_hands.HandLandmark.RING_TIP]
            pinky_tip=hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

            frame_height,frame_width,c=img.shape

            thumb_x=int(thumb_tip.x*frame_width)
            thumb_y=int(thumb_tip.y*frame_height)
            Index_x=int(Index_tip.x*frame_width)
            Index_y=int(Index_tip.y*frame_height)
            middle_x=int(middle_tip.x*frame_width)
            middle_y=int(middle_tip.y*frame_height)
            ring_x=int(ring_tip.x*frame_width)
            ring_y=int(ring_tip.y*frame_height)
            pinky_x=int(pinky_tip.x*frame_width)
            pinky_y=int(pinky_tip.y*frame_height)

            cv2.circle(img,(thumb_x,thumb_y),10,(255,0,0),cv2.FILLED)
            cv2.circle(img,(Index_x,Index_y),10,(255,0,0),cv2.FILLED)
            cv2.circle(img,(middle_x,middle_y),10,(255,0,0),cv2.FILLED)
            cv2.circle(img,(ring_x,ring_y),10,(255,0,0),cv2.FILLED)
            cv2.circle(img,(pinky_x,pinky_y),10,(255,0,0),cv2.FILLED)

            current_time=time.time()
            if abs(thumb_x-Index_x)<30 and abs(thumb_y-Index_y)<30:
                if current_time-last_action_time>debounce_time:
                    cv2.putText(img,"picture captured",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                    last_action_time=current_time
                    cv2.imwrite(f"pic_{time.time()}.jgp",img)
                    print("saved picture")
            
            elif abs(thumb_x-middle_x)<30 and abs(thumb_y-middle_y)<30 or abs(thumb_x-ring_x)<30 and abs(thumb_y-ring_y)<30 or abs(thumb_x-pinky_x)<30 and abs(thumb_y-pinky_y)<30:
                if current_time-last_action_time>debounce_time:
                    current_filter=(current_filter+1)%len(filters)
                    last_action_time=current_time
                    print("switched filteer",filters[current_filter])
    
    filter_img=apply_filters(img,filters[current_filter])
    if filters[current_filter]=="GRAYSCALE":
        cv2.imshow("gesture control",cv2.cvtColor(filter_img,cv2.COLOR_GRAY2BGR))
    else:
        cv2.imssshow("Gesturecontrol",filter_img)
    
    if cv2.waitKey(1) & 0xFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()