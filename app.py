import streamlit as st
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
import plotly.express as px
import pandas as pd

# --- Page Config ---
st.set_page_config(
    page_title="Eigenfaces: Facial Recognition using PCA",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom Styling (Clean, Mobile-Friendly & Poster-Matched) ---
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
        margin-bottom: 1rem;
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
        margin-top: 0.35rem;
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
        margin-bottom: 0.45rem;
    }
    .explain-text {
        font-size: 0.92rem;
        color: #334155;
        line-height: 1.45;
        margin-bottom: 0.6rem;
    }
    .why-note {
        background-color: #F8FAFC;
        border-left: 3px solid #5DA5DA;
        padding: 0.5rem 0.75rem;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #1E293B;
        margin-top: 0.6rem;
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


# --- Hero Banner ---
st.markdown(
    """
    <div class="hero-box">
        <div class="main-title">Facial Recognition using PCA</div>
        <div class="sub-title">
            Instead of comparing all <b>4,096 pixels</b> in a photo, Principal Component Analysis (PCA) summarizes a face into just <b>K key numbers</b>—making recognition fast, compact, and resistant to noise.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Top Control Panel ---
with st.container(border=True):
    ctrl_col1, ctrl_col2 = st.columns(2, gap="large")

    with ctrl_col1:
        person_id = st.slider(
            "1. Pick a Person to Test (Subject #0–39):",
            min_value=0,
            max_value=39,
            value=12,
        )
        x = X_test[:, person_id : person_id + 1]
        true_label = y_test[person_id]
        st.caption(f"Testing an unseen photo of **Subject #{true_label}** against 360 saved photos.")

    with ctrl_col2:
        K = st.slider(
            "2. Detail Level — Number of Eigenfaces (K):",
            min_value=1,
            max_value=150,
            value=20,
        )
        st.caption(f"Summarizing 4,096 pixels using only **{K}** numbers.")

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
    "🎯 1. Recognition Demo",
    "🧩 2. Step-by-Step Math",
    "🗺️ 3. Face Space Map",
])

# ==========================================
# TAB 1: Main Recognition Experience
# ==========================================
with tab1:
    left_box, right_box = st.columns([1, 1.55], gap="large")

    with left_box:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 4 — Reconstruct</span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="explain-text">We rebuild the face from its <b>K weights</b> to check if the person is still recognizable.</div>',
                unsafe_allow_html=True,
            )
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(to_img(x), caption="Original (4,096 px)", use_container_width=True)
            with img_c2:
                st.image(to_img(z), caption=f"Rebuilt ({K} numbers)", use_container_width=True)
            st.latex(r"z = a + F \cdot w")
            st.markdown(
                '<div class="why-note"><b>Why it matters:</b> If ~20 numbers still look like the same person, we don\'t need to store thousands of pixels.</div>',
                unsafe_allow_html=True,
            )

    with right_box:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 5 — Identify</span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="explain-text">We measure the straight-line distance between the input\'s <b>K weights</b> and every face in our database.</div>',
                unsafe_allow_html=True,
            )
            st.latex(r"\text{Distance} = \|w_1 - w_2\|_2")
            m_cols = st.columns(3)
            for rank, idx in enumerate(top3_idx):
                dist = distances[idx]
                matched_subject = y_train[idx]
                with m_cols[rank]:
                    title = "🏆 Best Match" if rank == 0 else f"#{rank + 1} Closest"
                    st.markdown(f"**{title}**")
                    st.image(to_img(X_train[:, idx]), use_container_width=True)
                    st.metric(label=f"Subject #{matched_subject}", value=f"d = {dist:.1f}")
                    if rank == 0:
                        if matched_subject == true_label:
                            st.success("Correct match!")
                        else:
                            st.error(f"Actual: #{true_label}")
            st.markdown(
                '<div class="why-note"><b>Why it matters:</b> Smaller distance means two faces share similar weights—and likely belong to the same person.</div>',
                unsafe_allow_html=True,
            )

# ==========================================
# TAB 2: Step-by-Step Math (Steps 1–4)
# ==========================================
with tab2:
    row1_c1, row1_c2 = st.columns([1, 2.1], gap="medium")

    with row1_c1:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 1 — Center the Data</span>', unsafe_allow_html=True)
            st.latex(r"C = A - a")
            st.image(to_img(mean_face), caption="Mean Face (a)", width=150)
            st.markdown(
                '<div class="why-note"><b>Why subtract the average face?</b> Everyone has two eyes, a nose, and a mouth. Removing what we all share leaves only what makes each person unique.</div>',
                unsafe_allow_html=True,
            )

    with row1_c2:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 2 — Find Eigenfaces</span>', unsafe_allow_html=True)
            st.latex(r"S = C \cdot C^T \implies \text{Top Eigenvectors } (F)")
            ef_cols = st.columns(6)
            for i in range(6):
                with ef_cols[i]:
                    st.image(to_img(eigenfaces[:, i]), caption=f"EF #{i + 1}", use_container_width=True)
            st.markdown(
                '<div class="why-note"><b>What are Eigenfaces?</b> They are ghostly "building-block" patterns capturing the biggest differences across faces (lighting, face shape, glasses, facial hair).</div>',
                unsafe_allow_html=True,
            )

    row2_c1, row2_c2 = st.columns([1.4, 1], gap="medium")

    with row2_c1:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 3 — Project to K Weights</span>', unsafe_allow_html=True)
            st.latex(r"w = F^T (x - a)")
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
                height=205,
            )
            fig_w.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_w, use_container_width=True)
            st.markdown(
                '<div class="why-note"><b>Why project?</b> It scores how strongly each eigenface appears in this person—turning a 4,096-pixel image into a short numeric fingerprint.</div>',
                unsafe_allow_html=True,
            )

    with row2_c2:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 4 — How K Affects Quality</span>', unsafe_allow_html=True)
            st.latex(r"z = a + F \cdot w")
            k_cols = st.columns(3)
            for idx, k_val in enumerate([1, 20, 100]):
                F_tmp = eigenfaces[:, :k_val]
                z_tmp = mean_face + F_tmp @ (F_tmp.T @ x_centered)
                with k_cols[idx]:
                    st.image(to_img(z_tmp), caption=f"K = {k_val}", use_container_width=True)
            st.markdown(
                '<div class="why-note"><b>Why tune K?</b> Too few eigenfaces (K=1) looks generic; K=20–50 captures identity without storing redundant pixel detail.</div>',
                unsafe_allow_html=True,
            )

# ==========================================
# TAB 3: 2D Face Space Map
# ==========================================
with tab3:
    with st.container(border=True):
        st.markdown('<span class="step-badge">Visualizing Face Space</span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-text">Plotting every database photo using just its first two weights <b>(w₁, w₂)</b> shows how PCA groups similar faces together.</div>',
            unsafe_allow_html=True,
        )

        W_2d = eigenfaces[:, :2].T @ (X_train - mean_face)
        w_query_2d = eigenfaces[:, :2].T @ x_centered

        scatter_df = pd.DataFrame({
            "w1 (1st Eigenface weight)": W_2d[0],
            "w2 (2nd Eigenface weight)": W_2d[1],
            "Group": [
                "Same Person (Database)" if lbl == true_label else "Other People"
                for lbl in y_train
            ],
        })

        fig_space = px.scatter(
            scatter_df,
            x="w1 (1st Eigenface weight)",
            y="w2 (2nd Eigenface weight)",
            color="Group",
            color_discrete_map={"Same Person (Database)": "#2ECC71", "Other People": "#5DA5DA"},
            opacity=0.7,
            height=380,
        )
        fig_space.add_scatter(
            x=[w_query_2d[0, 0]],
            y=[w_query_2d[1, 0]],
            mode="markers",
            marker=dict(color="#E04F4F", size=16, symbol="star"),
            name="Selected Test Face",
        )
        fig_space.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_space, use_container_width=True)
        st.markdown(
            '<div class="why-note"><b>Why a map?</b> Photos of the same person (green dots) cluster near the red star because their eigenface weights are nearly identical.</div>',
            unsafe_allow_html=True,
        )