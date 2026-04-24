import cv2
import numpy as np

# Initialize HOG descriptor for people detection
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Load pre-trained face mask detection model (deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel)
face_net = cv2.dnn.readNet('deploy.prototxt', 'res10_300x300_ssd_iter_140000.caffemodel')
mask_net = cv2.dnn.readNet('mask_detector.prototxt', 'mask_detector.caffemodel')

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.resize(frame, (640, 480))

    # Detect people
    boxes, _ = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
    people_count = len(boxes)

    # Mask detection counters
    mask_count = 0
    no_mask_count = 0

    for (x, y, w, h) in boxes:
        person_roi = frame[y:y + h, x:x + w]
        
        # Face detection
        blob = cv2.dnn.blobFromImage(person_roi, 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()
        
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (fx, fy, fw, fh) = box.astype('int')
                
                face = person_roi[fy:fy + fh, fx:fx + fw]
                
                if face.size != 0:
                    blob = cv2.dnn.blobFromImage(face, 1.0, (224, 224), (104.0, 177.0, 123.0))
                    mask_net.setInput(blob)
                    mask_predictions = mask_net.forward()
                    mask, withoutMask = mask_predictions[0]

                    if mask > withoutMask:
                        color = (0, 255, 0)
                        label = "Mask"
                        mask_count += 1
                    else:
                        color = (0, 0, 255)
                        label = "No Mask"
                        no_mask_count += 1

                    cv2.rectangle(frame, (x + fx, y + fy), (x + fx + fw, y + fy + fh), color, 2)
                    cv2.putText(frame, label, (x + fx, y + fy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

    # Display count
    cv2.putText(frame, f"People Count: {people_count}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Mask: {mask_count} | No Mask: {no_mask_count}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("People and Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
