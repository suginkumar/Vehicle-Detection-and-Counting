import cv2

cap = cv2.VideoCapture("traffic.mp4")

fgbg = cv2.createBackgroundSubtractorMOG2()

count = 0
line_position = 300

while True:
    ret, frame = cap.read()
    if not ret:
        break

    fgmask = fgbg.apply(frame)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 1500:
            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            if cy > line_position and cy < line_position + 10:
                count += 1

    cv2.line(frame, (0,line_position), (800,line_position), (0,0,255), 2)
    cv2.putText(frame, "Count: "+str(count), (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Vehicle Detection", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
