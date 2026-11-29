import streamlit as st
import hashlib
import httpx

# -------------------------
# 1. Page configuration
# -------------------------
st.set_page_config(
    page_title="AgroVision",
    page_icon="🌿",
    layout="wide"
)

# -------------------------
# 2. Custom styling
# -------------------------
st.markdown("""
<style>
.stApp {
    background-color: #f5f7f2;
}

[data-testid="stSidebar"] {
    background-color: #173f35;
}

[data-testid="stSidebar"] * {
    color: #f4f7f2;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #173f35;
}

.subtitle {
    font-size: 16px;
    color: #6b786f;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4eae2;
    min-height: 135px;
}

.info-label {
    color: #728076;
    font-size: 14px;
}

.info-value {
    font-size: 28px;
    font-weight: 700;
    color: #173f35;
    margin-top: 8px;
}

.info-note {
    font-size: 13px;
    color: #839087;
}

.section-title {
    color: #173f35;
    font-size: 23px;
    font-weight: 650;
}

div.stButton > button {
    background-color: #246b50;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
}

div.stButton > button:hover {
    background-color: #194c39;
    color: white;
    border: none;
}
</style>
""", unsafe_allow_html=True)


def go_to_screening():
    st.session_state.navigation = "Crop Screening"

def analyze_crop_image(image_bytes):
    response = httpx.post(
        "http://127.0.0.1:8000/api/v1/screening/predict",
        files={"file": image_bytes},
        timeout=60
    )

    response.raise_for_status()

    return response.json()

# -------------------------
# 3. Sidebar navigation
# -------------------------
with st.sidebar:
    st.markdown("## 🌿 AgroVision")
    st.caption("AI Crop Health Platform")
    st.divider()

    selected_page = st.radio(
        "Navigation",
        ["Dashboard", "Crop Screening", "Screening History", "My Profile"],
        key="navigation"
    )

    st.divider()
    st.caption("Crop health intelligence")
    st.caption("Version 0.1 · Development")

# -------------------------
# 4. Dashboard page
# -------------------------
if selected_page == "Dashboard":

    # Welcome section
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #173f35, #2d7155);
            padding: 32px;
            border-radius: 18px;
            margin-bottom: 25px;
        ">
            <h1 style="color: white; margin-bottom: 8px;">
                Welcome to AgroVision 🌱
            </h1>
            <p style="color: #e0eee5; font-size: 17px; margin-bottom: 0;">
                Your intelligent crop health companion.
                Detect diseases, monitor crop health, and make informed decisions.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Overview section
    st.markdown(
        '<div class="section-title">Crop Health Overview</div>',
        unsafe_allow_html=True
    )

    st.write("A summary of your crop screening activity.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Total Screenings</div>
            <div class="info-value">0</div>
            <div class="info-note">Total images analyzed</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Healthy Crops</div>
            <div class="info-value">0</div>
            <div class="info-note">Healthy results identified</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Diseases Detected</div>
            <div class="info-value">0</div>
            <div class="info-note">Disease cases identified</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Quick action section
    st.markdown(
        '<div class="section-title">Quick Actions</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.4, 1])

    with col1:
        st.markdown("""
            <div class="info-card">
                <h3 style="color:#173f35;">🔬 New Crop Screening</h3>
                <p style="color:#6b786f;">
                    Upload an image of a crop leaf and prepare it for
                    AI-powered disease screening.
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.button(
            "Start New Screening",
            use_container_width=True,
            on_click=go_to_screening
        )

    with col2:
        st.markdown("""
            <div class="info-card">
                <h3 style="color:#173f35;">📊 Screening History</h3>
                <p style="color:#6b786f;">
                    Review previous assessments and track your crop
                    screening activity over time.
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Recent activity
    st.markdown(
        '<div class="section-title">Recent Activity</div>',
        unsafe_allow_html=True
    )

    st.info("No screening activity yet. Start your first crop screening to see results here.")

    st.caption(
        "The AI prediction engine will become available once the model is integrated."
    )
# -------------------------
# 5. Crop screening page
# -------------------------
elif selected_page == "Crop Screening":

    # Page heading
    st.markdown(
        '<div class="main-title">Crop Screening 🔬</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a crop image to begin disease assessment.</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.write("")

    # Main layout
    upload_col, preview_col = st.columns([1, 1])

    # Image upload section
    with upload_col:

        st.markdown(
            '<div class="section-title">Upload Image</div>',
            unsafe_allow_html=True
        )

        uploaded_image = st.file_uploader(
            "Choose a crop or leaf image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of a plant leaf."
        )

        # Reset results when a different image is uploaded
        if uploaded_image is not None:

            image_hash = hashlib.sha256(uploaded_image.getvalue()).hexdigest()

            if st.session_state.get("last_image_hash") != image_hash:
                st.session_state.last_image_hash = image_hash
                st.session_state.show_demo_result = False

        else:
            st.session_state.show_demo_result = False
            st.session_state.last_image_hash = None

        st.caption("Supported formats: JPG, JPEG, PNG")

    # Preview section
    with preview_col:

        st.markdown(
            '<div class="section-title">Image Preview</div>',
            unsafe_allow_html=True
        )

        if uploaded_image is not None:

            st.image(
                uploaded_image,
                caption="Selected crop image",
                width = 350
            )

        else:

            st.markdown("""
                <div class="info-card" style="
                    min-height: 250px;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    text-align: center;
                ">
                    <div>
                        <div style="font-size: 45px;">🌿</div>
                        <p style="color: #728076;">
                            Your uploaded image preview<br>
                            will appear here.
                        </p>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # Disease Analysis
    st.divider()

    st.markdown(
        '<div class="section-title">Disease Analysis</div>',
        unsafe_allow_html=True
    )

    if uploaded_image is not None:

        if st.button("Analyze Crop Image", use_container_width=True):

            st.session_state.show_demo_result = False
            st.session_state.analysis_result = None
            
            with st.spinner("Analyzing crop image..."):

                image_bytes = uploaded_image.getvalue()

                try:
                    result = analyze_crop_image(image_bytes)

                    st.session_state.analysis_result = result
                    st.session_state.show_demo_result = True

                except httpx.HTTPError as e:
                    st.error(f"Backend request failed: {e}")

    else:

        st.button(
            "Analyze Crop Image",
            disabled=True,
            use_container_width=True
        )

    # Analysis Results
        
    st.write("")

    st.markdown(
        '<div class="section-title">Analysis Results</div>',
        unsafe_allow_html=True
    )

    if st.session_state.get("show_demo_result", False):

        result = st.session_state.analysis_result

        status = result.get("status")

        if status == "PREDICTION_AVAILABLE":

            st.success("Prediction completed successfully")

            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">DETECTED CONDITION</div>
                <h2 style="color:#173f35; margin-top:10px;">
                    {result.get("display_name", "Unknown")}
                </h2>
                <p style="color:#728076;">
                    Crop: {result.get("crop", "Unknown")}
                </p>
            </div>
            """, unsafe_allow_html=True)

            confidence = result.get("confidence", 0)

            st.markdown("**Prediction Confidence**")
            st.progress(float(confidence))
            st.caption(f"{confidence * 100:.2f}%")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Crop Health",
                    "Healthy" if result.get("is_healthy") else "Diseased"
                )

            with col2:
                st.metric(
                    "Prediction Status",
                    "Available"
                )

            # Top predictions
            st.markdown("### Top Predictions")

            for candidate in result.get("top_candidates", []):

                candidate_confidence = candidate.get("confidence", 0)

                st.write(
                    f"**{candidate.get('display_name', 'Unknown')}**"
                )

                st.progress(float(candidate_confidence))

                st.caption(
                    f"Confidence: {candidate_confidence * 100:.2f}%"
                )

        elif status == "ABSTAIN":

            st.warning("The model is uncertain about this image.")

            st.write(result.get("message", "Unable to make a confident prediction."))

            st.metric(
                "Highest Confidence",
                f"{result.get('confidence', 0) * 100:.2f}%"
            )

            st.markdown("### Possible Predictions")

            for candidate in result.get("top_candidates", []):

                candidate_confidence = candidate.get("confidence", 0)

                st.write(candidate.get("display_name", "Unknown"))

                st.progress(float(candidate_confidence))

                st.caption(
                    f"{candidate_confidence * 100:.2f}% confidence"
                )

        elif status == "INVALID_IMAGE":

            st.error("Image validation failed")

            st.write(result.get("message", "The uploaded image could not be processed."))

            if result.get("reason"):
                st.caption(f"Reason: {result['reason']}")

        else:

            st.error("Unexpected response from the prediction model")

            st.json(result)

    else:

        st.info(
            "Upload a crop image and click Analyze Crop Image "
            "to view the prediction results."
        )

    

# -------------------------
# 6. Screening history page
# -------------------------
elif selected_page == "Screening History":

    st.markdown(
        '<div class="main-title">Screening History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Review your previous crop assessments.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.info("You haven't performed any screenings yet.")

# -------------------------
# 7. Profile page
# -------------------------
elif selected_page == "My Profile":

    st.markdown(
        '<div class="main-title">My Profile</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your AgroVision account details.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.text_input("Full Name", placeholder="Your name")
    st.text_input("Email Address", placeholder="Your email")
    st.button("Save Profile", disabled=True)

    st.caption("Profile editing will be connected to the backend later.")