# Drowsiness Detection System

A real-time drowsiness detection system that uses a Convolutional Neural Network (CNN) to classify eye states (open/closed) and alerts the user when signs of drowsiness are detected through a webcam feed.

## How It Works

1. A CNN was trained on a dataset of open and closed eye images to classify eye state with ~99.7% validation accuracy.
2. OpenCV's Haar Cascade classifiers detect the face and eyes in real-time from webcam video.
3. Each detected eye is cropped, resized, and passed to the trained CNN for prediction.
4. If eyes remain closed for a set number of consecutive frames, the system displays a "DROWSY! WAKE UP!" alert with an audio beep.

## Tech Stack

- **TensorFlow / Keras** — CNN model training and inference
- **OpenCV** — face/eye detection and real-time video processing
- **NumPy** — image array processing

## Model Details

- Trained on the MRL Eye Dataset (4,000 labeled images: open/closed eyes)
- CNN architecture: 2 convolutional blocks + dense layers
- Validation accuracy: ~99.7%

## Demo

**Active (eyes open):**
![Active state](active_screenshot.png)

**Drowsy alert (eyes closed):**
![Drowsy state](drowsy_screenshot.png)

## Future Improvements

- Replace Haar Cascade with a more robust face/eye landmark detector (e.g., MediaPipe) for better accuracy in varied lighting conditions
- Add Eye Aspect Ratio (EAR) based detection as an alternative/complementary method
- Deploy as a lightweight web app for easier demoing
