
import streamlit as st
import cv2
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from PIL import Image, ImageOps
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
    # Using SVD on C (4096 x 360) is numerically stable and instant
    U, S_vals, Vt = np.linalg.svd(C, full_matrices=False)
    # Columns of U are the orthonormal eigenfaces sorted by largest singular value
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
        # Pick the largest detected face
        x_f, y_f, w_f, h_f = max(faces, key=lambda rect: rect[2] * rect[3])
        # Slight vertical adjustment to match Olivetti crop (eyebrows to chin)
        y_start = max(0, y_f + int(0.08 * h_f))
        y_end = min(gray.shape[0], y_f + int(0.98 * h_f))
        x_start = max(0, x_f + int(0.05 * w_f))
        x_end = min(gray.shape[1], x_f + int(0.95 * w_f))
        face_crop = gray[y_start:y_end, x_start:x_end]
        st.sidebar.success("✅ Face detected & cropped!")
    else:
        st.sidebar.warning("⚠️ No face auto-detected—using center crop. Try facing the camera directly in bright light.")
        h, w = gray.shape
        min_dim = min(h, w)
        top = (h - min_dim) // 2
        left = (w - min_dim) // 2
        face_crop = gray[top : top + min_dim, left : left + min_dim]

    # Resize to 64x64 and normalize histogram/contrast to match Olivetti lighting
    face_64 = cv2.resize(face_crop, (64, 64), interpolation=cv2.INTER_AREA)
    face_64 = cv2.equalizeHist(face_64)
    arr = face_64.astype(np.float32) / 255.0
    return arr.reshape(4096, 1)    """Converts a webcam capture or uploaded photo into a 64x64 grayscale vector."""
    img = Image.open(uploaded_file).convert("L")
    # Center-crop to square
    w, h = img.size
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    img = img.crop((left, top, left + min_dim, top + min_dim))
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    img = ImageOps.autocontrast(img)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.reshape(4096, 1)


# --- Header ---
st.markdown('<div class="main-title">Facial Recognition</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">using PCA — Interactive Linear Algebra Demo</div>',
    unsafe_allow_html=True,
)
st.write(
    "Explore how a $64 \\times 64$ face ($L = 4096$ dimensions) is compressed into $K$ weights using **Eigenfaces**."
)

# --- Sidebar Controls ---
st.sidebar.header("🎛️ Controls")

input_mode = st.sidebar.radio(
    "1. Choose Input Face ($x$):",
    ["Dataset Test Face", "Take a Selfie (Webcam)", "Upload a Photo"],
)

if input_mode == "Dataset Test Face":
    person_id = st.sidebar.slider("Select Subject ID (0–39)", 0, 39, 12)
    x = X_test[:, person_id : person_id + 1]
    true_label = y_test[person_id]
elif input_mode == "Take a Selfie (Webcam)":
    cam_photo = st.sidebar.camera_input("Center your face in the frame")
    if cam_photo is not None:
        x = preprocess_uploaded_image(cam_photo)
        true_label = None
    else:
        st.info("📸 Take a photo in the sidebar or switch back to **Dataset Test Face**.")
        x = X_test[:, 0:1]
        true_label = y_test[0]
else:
    up_photo = st.sidebar.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    if up_photo is not None:
        x = preprocess_uploaded_image(up_photo)
        true_label = None
    else:
        st.info("📁 Upload an image in the sidebar or switch back to **Dataset Test Face**.")
        x = X_test[:, 0:1]
        true_label = y_test[0]

K = st.sidebar.slider(
    "2. Number of Eigenfaces ($K$):",
    min_value=1,
    max_value=150,
    value=20,
    help="Notice how K=1 looks like the mean face, while K=100 recovers fine details!",
)

variance_kept = np.sum(explained_variance[:K]) * 100
st.sidebar.metric(
    label="Compression Ratio",
    value=f"{4096 / K:.1f}x smaller",
    delta=f"{variance_kept:.1f}% variance retained",
)

# --- Math Execution (Steps 1 to 5 from Poster) ---
# Top K eigenfaces F (L x K)
F = eigenfaces[:, :K]

# Step 1: Center input face
x_centered = x - mean_face

# Step 3: Project face -> w = F^T (x - a)
w = F.T @ x_centered  # K x 1

# Step 4: Reconstruct face -> z = a + F * w
z = mean_face + F @ w  # L x 1

# Step 5: Recognize -> Project all training faces and compute Euclidean distance
W_train = F.T @ (X_train - mean_face)  # K x M
distances = np.linalg.norm(W_train - w, axis=0)  # M distances
sorted_indices = np.argsort(distances)
top3_idx = sorted_indices[:3]

# ==========================================
# SECTION 1: Step 1 & Step 2 (Mean & Eigenfaces)
# ==========================================
st.divider()
col1, col2 = st.columns([1, 2.2])

with col1:
    st.markdown('<span class="step-badge">Step 1</span> **Center the Data**', unsafe_allow_html=True)
    st.latex(r"C = A - a")
    st.image(to_img(mean_face), caption="Mean Face (a)", width=160)
    st.caption("Subtracting the average face removes shared facial structure so PCA captures what makes each person unique.")

with col2:
    st.markdown('<span class="step-badge">Step 2</span> **Top Eigenfaces ($F$)**', unsafe_allow_html=True)
    st.latex(r"S = C \cdot C^T \implies \text{Eigenvectors sorted by } \lambda")
    ef_cols = st.columns(6)
    for i in range(6):
        with ef_cols[i]:
            st.image(to_img(eigenfaces[:, i]), caption=f"EF #{i+1}", use_container_width=True)
    st.caption("The top $K$ orthonormal eigenvectors form the basis of 'Face Space'.")

# ==========================================
# SECTION 2: Step 3 & Step 4 (Projection & Reconstruction)
# ==========================================
st.divider()
st.markdown('<span class="step-badge">Steps 3 & 4</span> **Project & Reconstruct**', unsafe_allow_html=True)

r_col1, r_col2, r_col3, r_col4 = st.columns([1, 1.5, 1, 1.2])

with r_col1:
    st.markdown("**Original Face ($x$)**")
    st.image(to_img(x), caption="4,096 pixels", width=180)

with r_col2:
    st.markdown("**Step 3: Project to $K$ Weights**")
    st.latex(r"w = F^T (x - a)")
    # Show bar chart of first min(K, 10) weights
    num_show = min(K, 10)
    weight_df = pd.DataFrame({
        "Eigenface": [f"w_{i+1}" for i in range(num_show)],
        "Weight": w[:num_show].flatten(),
    })
    fig_w = px.bar(
        weight_df,
        x="Eigenface",
        y="Weight",
        color="Weight",
        color_continuous_scale="RdBu_r",
        height=210,
    )
    fig_w.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_w, use_container_width=True)

with r_col3:
    st.markdown(f"**Step 4: Reconstruct ($K={K}$)**")
    st.image(to_img(z), caption=f"z = a + F·w ({K} weights)", width=180)

with r_col4:
    st.markdown("**Effect of $K$**")
    st.write("Compare reconstructions across $K$:")
    mini_cols = st.columns(3)
    for idx, k_val in enumerate([1, 20, 100]):
        F_tmp = eigenfaces[:, :k_val]
        z_tmp = mean_face + F_tmp @ (F_tmp.T @ x_centered)
        with mini_cols[idx]:
            st.image(to_img(z_tmp), caption=f"K={k_val}", use_container_width=True)

# ==========================================
# SECTION 3: Step 5 (Recognition in Face Space)
# ==========================================
st.divider()
st.markdown('<span class="step-badge">Step 5</span> **Recognize via Nearest Neighbor in Face Space**', unsafe_allow_html=True)
st.latex(r"\text{Distance} = \|w_1 - w_2\|_2")

rec_col1, rec_col2 = st.columns([1.3, 1.5])

with rec_col1:
    st.markdown("**2D Face Space Projection $(w_1, w_2)$**")
    # Plot all training faces in (w1, w2) space
    W_2d = eigenfaces[:, :2].T @ (X_train - mean_face)
    w_query_2d = eigenfaces[:, :2].T @ x_centered

    scatter_df = pd.DataFrame({
        "w1": W_2d[0],
        "w2": W_2d[1],
        "Category": [
            "Same Person (Gallery)" if (true_label is not None and lbl == true_label) else "Other People"
            for lbl in y_train
        ],
    })

    fig_space = px.scatter(
        scatter_df,
        x="w1",
        y="w2",
        color="Category",
        color_discrete_map={"Same Person (Gallery)": "#2ECC71", "Other People": "#5DA5DA"},
        opacity=0.65,
        height=320,
    )
    # Add query point as a red star
    fig_space.add_scatter(
        x=[w_query_2d[0, 0]],
        y=[w_query_2d[1, 0]],
        mode="markers",
        marker=dict(color="#E04F4F", size=14, symbol="star"),
        name="New Face (Query)",
    )
    fig_space.update_layout(margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_space, use_container_width=True)

with rec_col2:
    st.markdown("**Top 3 Closest Matches in Database**")
    match_cols = st.columns(3)
    for rank, idx in enumerate(top3_idx):
        dist = distances[idx]
        matched_subject = y_train[idx]
        with match_cols[rank]:
            border_label = "🏆 Closest Match" if rank == 0 else f"Rank #{rank+1}"
            st.markdown(f"**{border_label}**")
            st.image(to_img(X_train[:, idx]), use_container_width=True)
            st.metric(label=f"Subject #{matched_subject}", value=f"d = {dist:.2f}")
            if true_label is not None and rank == 0:
                if matched_subject == true_label:
                    st.success("✅ Correct Match!")
                else:
                    st.error(f"❌ True: #{true_label}")