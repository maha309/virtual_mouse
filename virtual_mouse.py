import cv2
import mediapipe as mp
import pyautogui

pyautogui.FAILSAFE = False   # prevent failsafe crash

cap = cv2.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(max_num_hands=1)
drawing_utils = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hand_detector.process(rgb)
    hands = output.multi_hand_landmarks

    if hands:
        hand = hands[0]
        drawing_utils.draw_landmarks(frame, hand)

        landmarks = hand.landmark

        # Index finger tip
        index_finger = landmarks[8]
        ix = int(index_finger.x * w)
        iy = int(index_finger.y * h)
        cv2.circle(frame, (ix, iy), 10, (0, 255, 255), -1)

        # Convert hand coordinates to screen coordinates
        index_x = index_finger.x * screen_w
        index_y = index_finger.y * screen_h

        # Move cursor ALWAYS
        pyautogui.moveTo(index_x, index_y)

        # Thumb tip
        thumb = landmarks[4]
        tx = int(thumb.x * w)
        ty = int(thumb.y * h)
        cv2.circle(frame, (tx, ty), 10, (255, 255, 0), -1)

        distance = abs(iy - ty)

        # ----------------------
        # CLICK (index + thumb close)
        # ----------------------
        if distance < 25:
            pyautogui.click()
            pyautogui.sleep(0.3)

        # ----------------------
        # SCROLL using middle finger
        # ----------------------
        middle = landmarks[12]
        my = int(middle.y * h)

        scroll_distance = iy - my

        if scroll_distance > 40:
            pyautogui.scroll(-30)  # scroll down

        elif scroll_distance < -40:
            pyautogui.scroll(30)   # scroll up

    cv2.imshow("Virtual Mouse", frame)

    # Press Q to quit
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
