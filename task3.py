import os
import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk

from PIL import Image, ImageTk
from tkinter import filedialog, messagebox

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.utils import to_categorical

MODEL_FILE = "cnn_model.h5"

# ==========================================
# TRAIN MODEL IF NOT EXISTS
# ==========================================

if not os.path.exists(MODEL_FILE):

    print("Training CNN Model...")

    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

    X_train = X_train / 255.0
    X_test = X_test / 255.0

    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = Sequential([

        Conv2D(
            32,
            (3, 3),
            activation='relu',
            input_shape=(28, 28, 1)
        ),

        MaxPooling2D((2, 2)),

        Conv2D(
            64,
            (3, 3),
            activation='relu'
        ),

        MaxPooling2D((2, 2)),

        Flatten(),

        Dense(
            128,
            activation='relu'
        ),

        Dense(
            10,
            activation='softmax'
        )
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train,
        y_train,
        epochs=5,
        validation_data=(X_test, y_test)
    )

    model.save(MODEL_FILE)

    print("Model Saved Successfully!")

else:

    print("Loading Existing Model...")
    model = load_model(MODEL_FILE)


# ==========================================
# SMART PREPROCESSING
# Handles: white-bg, dark-bg, colored,
#          decorative, metallic images
# ==========================================

def smart_preprocess(file_path):

    # Read as grayscale
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise Exception("Could not read image. Please check the file path.")

    # ── Step 1: Resize to a working resolution before thresholding ──
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)

    # ── Step 2: Enhance contrast with CLAHE ──
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # ── Step 3: Detect background tone (dark or light) ──
    # Sample corners to estimate background brightness
    h, w = img.shape
    corners = [
        img[0:10, 0:10],
        img[0:10, w-10:w],
        img[h-10:h, 0:10],
        img[h-10:h, w-10:w]
    ]
    bg_brightness = np.mean([region.mean() for region in corners])

    # ── Step 4: Adaptive threshold to isolate digit ──
    # Use Otsu's method for automatic threshold
    _, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # If background is DARK → digit is brighter → invert so digit = white
    if bg_brightness < 128:
        otsu = cv2.bitwise_not(otsu)

    # ── Step 5: Morphological cleanup ──
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN,  kernel, iterations=1)

    # ── Step 6: Find largest contour (the digit) and crop tightly ──
    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Pick the largest contour — most likely the digit
        largest = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(largest)

        # Add padding around the digit (MNIST style)
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + cw + pad)
        y2 = min(h, y + ch + pad)

        otsu = otsu[y1:y2, x1:x2]

    # ── Step 7: Resize to 28x28 (MNIST input size) ──
    final = cv2.resize(otsu, (28, 28), interpolation=cv2.INTER_AREA)

    # ── Step 8: Normalize to [0, 1] ──
    final = final.astype(np.float32) / 255.0

    # ── Step 9: Reshape for model input ──
    final = final.reshape(1, 28, 28, 1)

    return final


# ==========================================
# PREDICT DIGIT
# ==========================================

def predict_digit():

    file_path = path_entry.get().strip()

    if not file_path:
        messagebox.showerror("Error", "Please select an image first.")
        return

    if not os.path.exists(file_path):
        messagebox.showerror("Error", "Image path not found.")
        return

    try:

        # ── Show the original image in GUI ──
        image = Image.open(file_path)
        image.thumbnail((250, 250))
        photo = ImageTk.PhotoImage(image)
        image_label.config(image=photo)
        image_label.image = photo

        # ── Preprocess & Predict ──
        processed = smart_preprocess(file_path)

        prediction = model.predict(processed, verbose=0)

        digit      = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        result_label.config(
            text=f"Predicted Digit: {digit}"
        )

        confidence_label.config(
            text=f"Confidence: {confidence:.2f}%"
        )

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ==========================================
# UPLOAD IMAGE
# ==========================================

def upload_image():

    file_path = filedialog.askopenfilename(
        title="Select Digit Image",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
            ("All Files", "*.*")
        ]
    )

    if file_path:
        path_entry.delete(0, tk.END)
        path_entry.insert(0, file_path)
        predict_digit()


# ==========================================
# GUI
# ==========================================

root = tk.Tk()
root.title("Handwritten Digit Recognition")
root.geometry("700x700")
root.configure(bg="white")

# Title
title = tk.Label(
    root,
    text="Handwritten Digit Recognition",
    font=("Arial", 24, "bold"),
    bg="white"
)
title.pack(pady=20)

# Path entry + Browse button
path_frame = tk.Frame(root, bg="white")
path_frame.pack(pady=5)

path_entry = tk.Entry(
    path_frame,
    font=("Arial", 12),
    width=42
)
path_entry.pack(side=tk.LEFT, padx=5)

browse_btn = tk.Button(
    path_frame,
    text="Browse",
    font=("Arial", 11),
    command=upload_image
)
browse_btn.pack(side=tk.LEFT)

# Upload & Predict button
upload_btn = tk.Button(
    root,
    text="Upload & Predict",
    font=("Arial", 14, "bold"),
    command=upload_image,
    width=20
)
upload_btn.pack(pady=10)

# Image display
image_label = tk.Label(root, bg="white")
image_label.pack(pady=10)

# Hint label
hint_label = tk.Label(
    root,
    text="Works with: handwritten, printed, dark/light backgrounds, colored digits",
    font=("Arial", 10),
    bg="white",
    fg="gray"
)
hint_label.pack()

# Result labels
result_label = tk.Label(
    root,
    text="",
    font=("Arial", 22, "bold"),
    bg="white",
    fg="blue"
)
result_label.pack(pady=10)

confidence_label = tk.Label(
    root,
    text="",
    font=("Arial", 18),
    bg="white",
    fg="green"
)
confidence_label.pack(pady=5)

root.mainloop()
