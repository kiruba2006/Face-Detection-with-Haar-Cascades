# WORKSHOP – FACE DETECTION USING HAAR CASCADES WITH OPENCV AND MATPLOTLIB

---

# Aim

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI from an image.

ii) Perform face detection using Haar Cascades in static images.

iii) Perform eye detection in images.

iv) Perform face detection with label in real-time video from webcam.

---

# Software Required

* Anaconda – Python 3.7 or above
* OpenCV Library (opencv-python)
* Matplotlib Library (matplotlib)
* Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

---

# Algorithm

## I) Load and Display Images

### Step 1:

Import necessary packages: NumPy, OpenCV, and Matplotlib.

### Step 2:

Load grayscale images using `cv2.imread()` with flag 0.

### Step 3:

Display images using `plt.imshow()` with `cmap='gray'`.

---

## II) Load Haar Cascade Classifiers

### Step 1:

Load face and eye cascade XML files.

---

## III) Perform Face Detection in Images

### Step 1:

Define a function `detect_face()` that copies the input image.

### Step 2:

Use `face_cascade.detectMultiScale()` to detect faces.

### Step 3:

Draw white rectangles around detected faces.

### Step 4:

Return the processed image with rectangles.

---

## IV) Perform Eye Detection in Images

### Step 1:

Define a function `detect_eyes()` that copies the input image.

### Step 2:

Use `eye_cascade.detectMultiScale()` to detect eyes.

### Step 3:

Draw white rectangles around detected eyes.

### Step 4:

Return the processed image with rectangles.

---

## V) Display Detection Results on Images

### Step 1:

Call `detect_face()` or `detect_eyes()` on loaded images.

### Step 2:

Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted.

---

## VI) Perform Face Detection on Real-Time Webcam Video

### Step 1:

Capture video from webcam using `cv2.VideoCapture(0)`.

### Step 2:

Loop continuously to read frames from webcam.

### Step 3:

Apply `detect_face()` function on each frame.

### Step 4:

Display video frames with rectangles around detected faces.

### Step 5:

Exit when ESC key is pressed.

### Step 6:

Release video capture and destroy all OpenCV windows.

---

# Program

### Developed By : Kiruba RC

### Register Number : 212224230125

```python
import cv2
import matplotlib.pyplot as plt

# --------------------------------------------------
# Load Images
# --------------------------------------------------
withglass = cv2.imread('pic.png', 0)
group = cv2.imread('group.jpeg', 0)

# Check images loaded successfully
if withglass is None:
    print("Error: pic.png not found")

if group is None:
    print("Error: group.jpeg not found")

# Display Images
plt.imshow(withglass, cmap='gray')
plt.title("With Glasses")
plt.axis('off')
plt.show()

plt.imshow(group, cmap='gray')
plt.title("Group Image")
plt.axis('off')
plt.show()

# --------------------------------------------------
# Load Haar Cascades
# --------------------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Verify cascades loaded
if face_cascade.empty():
    print("Error loading face cascade")

if eye_cascade.empty():
    print("Error loading eye cascade")

# --------------------------------------------------
# Face Detection
# --------------------------------------------------
def detect_face(img):

    face_img = img.copy()

    faces = face_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img,
                      (x, y),
                      (x + w, y + h),
                      (255, 255, 255),
                      2)

    return face_img

# Detect faces in image with glasses
result = detect_face(withglass)

plt.imshow(result, cmap='gray')
plt.title("Face Detection - With Glasses")
plt.axis('off')
plt.show()

# Detect faces in group image
result = detect_face(group)

plt.imshow(result, cmap='gray')
plt.title("Face Detection - Group")
plt.axis('off')
plt.show()

# --------------------------------------------------
# Adjusted Face Detection
# --------------------------------------------------
def adj_detect_face(img):

    face_img = img.copy()

    faces = face_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img,
                      (x, y),
                      (x + w, y + h),
                      (255, 255, 255),
                      2)

    return face_img

result = adj_detect_face(group)

plt.imshow(result, cmap='gray')
plt.title("Adjusted Face Detection")
plt.axis('off')
plt.show()

# --------------------------------------------------
# Eye Detection
# --------------------------------------------------
def detect_eyes(img):

    eye_img = img.copy()

    eyes = eye_cascade.detectMultiScale(
        eye_img,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(eye_img,
                      (x, y),
                      (x + w, y + h),
                      (255, 255, 255),
                      2)

    return eye_img

# Detect eyes in image with glasses
result = detect_eyes(withglass)

plt.imshow(result, cmap='gray')
plt.title("Eye Detection")
plt.axis('off')
plt.show()
```

---

# Output

## Input Images

<img width="518" height="541" alt="image" src="https://github.com/user-attachments/assets/2a0bd40a-0dc3-4e5a-9161-48dcff59b470" />


<img width="451" height="532" alt="image" src="https://github.com/user-attachments/assets/98d3c247-b384-428b-a167-2b313385e1d4" />


---

## Face Detection

<img width="495" height="531" alt="image" src="https://github.com/user-attachments/assets/f24f20b3-5fa4-4780-a93d-4a6b65deb98c" />


<img width="529" height="546" alt="image" src="https://github.com/user-attachments/assets/e6bd0085-dc95-481f-94e8-616f90f2110b" />


---

## Eye Detection

<img width="498" height="523" alt="image" src="https://github.com/user-attachments/assets/f6e6c9eb-83c4-4046-8baf-b9c27fe96019" />



---

# Result

Thus, the Python program using OpenCV to perform image manipulations for face detection and eye detection using Haar Cascade Classifiers was executed successfully.
