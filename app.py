import streamlit as st
import cv2
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from PIL import Image
import plotly.express as px
import pandas as pd

# --- Page Config ---
st.set_page_config(
    page_title="Eigenfaces: Facial Recognition using PCA",
    page_icon="🎭",
    layout="wide",
)

# --- Custom Styling to match Poster Aesthetics ---
st.markdown(
    """
    <style>
    .main-title {
        color: #E04F4F;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-title {
        color: #2B3A4A;
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: -10px;
        margin-bottom: 20px;
    }
    .step-badge {
        background-color: #5DA5DA;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load & Compute PCA / Eigenfaces (Cached for speed) ---
@st.cache_resource
def load_and_fit_pca():
    # Olivetti dataset: 400 images (40 people x 10 images), 64x64 pixels = 4096 features
    data = fetch_olivetti_faces(shuffle=False)
    images = data.images  # (400, 64, 64)
    targets = data.target  # (400,)

    # Split: 9 images per person for Training Gallery (360), 1 image per person for Test (40)
    train_idx = [i for i in range(400) if i % 10 != 9]
    test_idx = [i for i in range(400) if i % 10 == 9]

    X_train = images[train_idx].reshape(len(train_idx), -1).T  # Shape: L x M (4096 x 360)
    y_train = targets[train_idx]

    X_test = images[test_idx].reshape(len(test_idx), -1).T  # Shape: L x 40 (4096 x 40)
    y_test = targets[test_idx]

    # Step 1: Center the data (C = A - a)
    mean_face = np.mean(X_train, axis=1, keepdims=True)  # L x 1
    C = X_train - mean_face  # L x M

    # Step 2: Find the eigenfaces via SVD (equivalent to eigenvectors of S = C @ C.T)
    U, S_vals, Vt = np.linalg.svd(C, full_matrices=False)
    eigenfaces = U  # L x 360
    explained_variance = (S_vals**2) / np.sum(S_vals**2)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "mean_face": mean_face,
        "eigenfaces": eigenfaces,
        "explained_variance": explained_variance,
    }


pca_data = load_and_fit_pca()
X_train = pca_data["X_train"]
y_train = pca_data["y_train"]
X_test = pca_data["X_test"]
y_test = pca_data["y_test"]
mean_face = pca_data["mean_face"]
eigenfaces = pca_data["eigenfaces"]
explained_variance = pca_data["explained_variance"]


def to_img(vec):
    """Reshapes a 4096 vector into a displayable 64x64 uint8 image."""
    img = vec.reshape(64, 64)
    img_min, img_max = img.min(), img.max()
    if img_max - img_min > 1e-8:
        img = (img - img_min) / (img_max - img_min)
    return (img * 255).astype(np.uint8)


def preprocess_uploaded_image(uploaded_file):
    """Detects and tightly crops the face (matching Olivetti framing), then converts to 64x64."""
    img = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Detect face using OpenCV's built-in Haar Cascade
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(faces) > 0:
        x_f, y_f, w_f, h_f = max(faces, key=lambda rect: rect[2] * rect[3])
        y_start = max(0, y_f + int(0.08 * h_f))
        y_end = min(gray.shape[0], y_f + int(0.98 * h_f))
        x_start = max(0, x_f + int(0.05 * w_f))
        x_end = min(gray.shape[1], x_f + int(0.95 * w_f))
        face_crop = gray[y_start:y_end, x_start:x_end]
        st.sidebar.success("✅ Face detected & cropped!")
    else:
        st.sidebar.warning("⚠️ No face auto-detected—using center crop. Try facing the camera directly in bright light.")
        h, w = gray.shape
        min_dim = min(h, w