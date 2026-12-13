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
    initial_sidebar_state="collapsed",
)

# --- Custom Styling (Mobile-Friendly & Poster-Matched) ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    .hero-box {
        background: linear-gradient(135deg, #F4F8FB 0%, #EBF3FA 100%);
        border-left: 6px solid #E04F4F;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .main-title {
        color: #E04F4F;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .sub-title {
        color: #2B3A4A;
        font-size: 1.05rem;
        font-weight: 500;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }
    .step-badge {
        background-color: #5DA5DA;
        color: white;
        padding: 3px 10px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.85rem;
        display: inline-block;
        margin-bottom: 0.4rem;
    }
    .card-header {
        font-weight: 700;
        font-size: 1rem;
        color: #2B3A4A;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Load & Compute PCA / Eigenfaces (Cached) ---
@st.cache_resource
def load_and_fit_pca():
    data = fetch_olivetti_faces(shuffle=False)
    images = data.images  # (400, 64, 64)
    targets = data.target  # (400,)

    # 9 images per person for Gallery (360), 1 image per person for Test (40)
    train_idx = [i for i in range(400) if i % 10 != 9]
    test_idx = [i for i in range(400) if i % 10 == 9]

    X_train = images[train_idx].reshape(len(train_idx), -1).T  # 4096 x 360
    y_train = targets[train_idx]

    X_test = images[test_idx].reshape(len(test_idx), -1).T  # 4096 x 40
    y_test = targets[test_idx]

    # Step 1: Center the data (C = A - a)
    mean_face = np.mean(X_train, axis=1, keepdims=True)
    C = X_train - mean_face

    # Step 2: Eigenfaces via SVD
    U, _, _ = np.linalg.svd(C, full_matrices=False)
    eigenfaces = U

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "mean_face": mean_face,
        "eigenfaces": eigenfaces,
    }


pca_data = load_and_fit_pca()
X_train = pca_data["X_train"]
y_train = pca_data["y_train"]
X_test = pca_data["X_test"]
y_test = pca_data["y_test"]
mean_face = pca_data["mean_face"]
eigenfaces = pca_data["eigenfaces"]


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
        status = ("success", "Face detected and auto-cropped!")
    else:
        h, w = gray.shape
        min_dim = min(h, w)
        top = (h - min_dim) // 2
        left = (w - min_dim) // 2
        face_crop = gray[top : top + min_dim, left : left + min_dim]
        status = ("warning", "No face auto-detected—used center crop. Face the camera directly in good lighting.")

    face_64 = cv2.resize(face_crop, (64, 64), interpolation=cv2.INTER_AREA)
    face_64 = cv2.equalizeHist(face_64)
    arr = face_64.astype(np.float32) / 255.0
    return arr.reshape(4096, 1), status


# --- Hero Banner ---
st.markdown(
    """
    <div class="hero-box">
        <div class="main-title">Facial Recognition using PCA</div>
        <div class="sub-title">Interactive Linear Algebra Demo — Turn a 4,096-pixel face into K eigenface weights</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Top Control Panel (No Sidebar Needed!) ---
with st.container(border=True):
    ctrl_col1, ctrl_col2 = st.columns([1.3, 1])

    with ctrl_col1:
        input_mode = st.segmented_control(
            "Step A — Choose a face to test:",
            options=["Dataset Face", "Take a Selfie", "Upload Photo"],
            default="Dataset Face",
        )
        # Fallback if user deselects segmented_control
        if input_mode is None:
            input_mode = "Dataset Face"

        status_msg = None
        if input_mode == "Dataset Face":
            person_id = st.slider("Pick a test person (Subject ID 0–39):", 0, 39, 12)
            x = X_test[:, person_id : person_id + 1]
            true_label = y_test[person_id]
        elif input_mode == "Take a Selfie":
            cam_photo = st.camera_input("Center your face in good lighting")
            if cam_photo is not None:
                x, status_msg = preprocess_uploaded_image(cam_photo)
                true_label = None
            else:
                x = X_test[:, 0:1]
                true_label = y_test[0]
        else:
            up_photo = st.file_uploader("Upload a clear front-facing photo", type=["jpg", "jpeg", "png"])
            if up_photo is not None:
                x, status_msg = preprocess_uploaded_image(up_photo)
                true_label = None
            else:
                x = X_test[:, 0:1]
                true_label = y_test[0]

        if status_msg:
            if status_msg[0] == "success":
                st.success(status_msg[1])
            else:
                st.warning(status_msg[1])

    with ctrl_col2:
        K = st.slider(
            "Step B — Number of Eigenfaces (K):",
            min_value=1,
            max_value=150,
            value=20,
            help="Slide left (K=1) for a blurry average face; slide right (K=100+) for sharp facial details.",
        )
        st.caption(
            f"Using **{K}** eigenfaces out of 4,096 pixels. "
            "Watch how the reconstructed face and closest matches update live below."
        )

# --- PCA Math Execution ---
F = eigenfaces[:, :K]
x_centered = x - mean_face
w = F.T @ x_centered
z = mean_face + F @ w

W_train = F.T @ (X_train - mean_face)
distances = np.linalg.norm(W_train - w, axis=0)
sorted_indices = np.argsort(distances)
top3_idx = sorted_indices[:3]

# --- Organized Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🎯 1. Live Recognition",
    "🧮 2. How PCA Reconstructs It",
    "🗺️ 3. 2D Face Space Map",
])

# ==========================================
# TAB 1: Main Recognition Experience
# ==========================================
with tab1:
    left_box, right_box = st.columns([1, 1.6], gap="large")

    with left_box:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Input vs. PCA Output</span>', unsafe_allow_html=True)
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(to_img(x), caption="Input Face (x)", use_container_width=True)
            with img_c2:
                st.image(to_img(z), caption=f"Reconstructed (K={K})", use_container_width=True)
            st.latex(r"z = a + F \cdot w")

    with right_box:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 5 — Closest Matches</span>', unsafe_allow_html=True)
            st.latex(r"\text{Distance} = \|w_{\text{input}} - w_{\text{database}}\|_2")
            m_cols = st.columns(3)
            for rank, idx in enumerate(top3_idx):
                dist = distances[idx]
                matched_subject = y_train[idx]
                with m_cols[rank]:
                    title = "🏆 #1 Best Match" if rank == 0 else f"#{rank + 1} Match"
                    st.markdown(f"**{title}**")
                    st.image(to_img(X_train[:, idx]), use_container_width=True)
                    st.metric(label=f"Subject #{matched_subject}", value=f"d = {dist:.2f}")
                    if rank == 0 and true_label is not None:
                        if matched_subject == true_label:
                            st.success("Correct!")
                        else:
                            st.error(f"Actual: #{true_label}")

# ==========================================
# TAB 2: Under the Hood (Steps 1–4)
# ==========================================
with tab2:
    row1_c1, row1_c2 = st.columns([1, 2.2], gap="medium")

    with row1_c1:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 1</span> **Mean Face ($a$)**', unsafe_allow_html=True)
            st.latex(r"C = A - a")
            st.image(to_img(mean_face), caption="Average of all 360 training faces", width=160)

    with row1_c2:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 2</span> **Top 6 Eigenfaces ($F$)**', unsafe_allow_html=True)
            st.latex(r"S = C \cdot C^T \implies \text{Top eigenvectors}")
            ef_cols = st.columns(6)
            for i in range(6):
                with ef_cols[i]:
                    st.image(to_img(eigenfaces[:, i]), caption=f"EF #{i + 1}", use_container_width=True)

    row2_c1, row2_c2 = st.columns([1.4, 1], gap="medium")

    with row2_c1:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 3</span> **Projection Weights ($w$)**', unsafe_allow_html=True)
            st.latex(r"w = F^T(x - a)")
            num_show = min(K, 10)
            weight_df = pd.DataFrame({
                "Eigenface": [f"w{i + 1}" for i in range(num_show)],
                "Weight": w[:num_show].flatten(),
            })
            fig_w = px.bar(
                weight_df,
                x="Eigenface",
                y="Weight",
                color="Weight",
                color_continuous_scale="RdBu_r",
                height=230,
            )
            fig_w.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_w, use_container_width=True)

    with row2_c2:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 4</span> **Effect of $K$**', unsafe_allow_html=True)
            st.latex(r"z = a + F \cdot w")
            k_cols = st.columns(3)
            for idx, k_val in enumerate([1, 20, 100]):
                F_tmp = eigenfaces[:, :k_val]
                z_tmp = mean_face + F_tmp @ (F_tmp.T @ x_centered)
                with k_cols[idx]:
                    st.image(to_img(z_tmp), caption=f"K = {k_val}", use_container_width=True)
            st.caption("More eigenfaces = sharper reconstruction.")

# ==========================================
# TAB 3: 2D Face Space Map
# ==========================================
with tab3:
    with st.container(border=True):
        st.markdown('<span class="step-badge">Face Space</span> **2D Projection onto First Two Eigenfaces $(w_1, w_2)$**', unsafe_allow_html=True)
        st.write("Each dot is a face in the database. The red star shows where your chosen face lands—closer points have smaller Euclidean distance.")

        W_2d = eigenfaces[:, :2].T @ (X_train - mean_face)
        w_query_2d = eigenfaces[:, :2].T @ x_centered

        scatter_df = pd.DataFrame({
            "w1 (Eigenface 1 weight)": W_2d[0],
            "w2 (Eigenface 2 weight)": W_2d[1],
            "Group": [
                "Same Person (Database)" if (true_label is not None and lbl == true_label) else "Other People"
                for lbl in y_train
            ],
        })

        fig_space = px.scatter(
            scatter_df,
            x="w1 (Eigenface 1 weight)",
            y="w2 (Eigenface 2 weight)",
            color="Group",
            color_discrete_map={"Same Person (Database)": "#2ECC71", "Other People": "#5DA5DA"},
            opacity=0.7,
            height=400,
        )
        fig_space.add_scatter(
            x=[w_query_2d[0, 0]],
            y=[w_query_2d[1, 0]],
            mode="markers",
            marker=dict(color="#E04F4F", size=16, symbol="star"),
            name="Your Selected Face",
        )
        fig_space.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_space, use_container_width=True)