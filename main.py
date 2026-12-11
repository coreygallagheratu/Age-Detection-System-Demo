import cv2

# the model predicts within these range
AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]

# OpenCV haar cascades used as face detectors
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Loads the age estimation model
age_net = cv2.dnn.readNet(
    "models/age_net.caffemodel",
    "models/age_deploy.prototxt"
)

# connects to the default webcam
cap = cv2.VideoCapture(0)

# continuous loop
while True:
    # captures current frame
    ret, frame = cap.read()

    if not ret:
        break

    # turns the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # gets face bounding box
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )


    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        # preprocesses image to work with caffe age detection model
        blob = cv2.dnn.blobFromImage(
            face,
            1.0,
            (227, 227),
            (78.4263377603, 87.7689143744, 114.895847746),
            swapRB=False
        )

        # the frame passes through the neural network
        age_net.setInput(blob)
        age_preds = age_net.forward()

        # returns the range that was predicted the most (0-1)
        age_group = AGE_BUCKETS[age_preds[0].argmax()]

        # Rough estimation based on GDL system
        if age_group in ["(0-2)", "(4-6)", "(8-12)", "(15-20)"]:
            category = "Under 24"
        else:
            category = "24 and Over"

        # Shows a visual of the bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Shows live the predicted age group
        cv2.putText(
            frame,
            f"{age_group} | {category}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # displays frame to suer
    cv2.imshow("Age Estimation", frame)

    # press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()