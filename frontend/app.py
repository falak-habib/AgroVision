import streamlit as st
import hashlib
import httpx
import textwrap

import base64
from pathlib import Path

API_BASE_URL = "http://127.0.0.1:8000"

# -------------------------
# 1. Page configuration
# -------------------------
st.set_page_config(
    page_title="AgroVision",
    page_icon="🌿",
    layout="wide"
)

# -------------------------
# Authentication state
# -------------------------

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "Login"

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

def register_user(full_name, email, password):

    response = httpx.post(
        "http://127.0.0.1:8000/api/v1/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": password
        },
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def login_user(email, password):

    response = httpx.post(
        "http://127.0.0.1:8000/api/v1/auth/login",
        data={
            "username": email,
            "password": password
        },
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# -------------------------
# 3. Authentication screen
# -------------------------

if not st.session_state.authenticated:

    # Load local background image
    bg_path = Path(__file__).parent / "assets" / "green_field2.png"

    if bg_path.exists():
        bg_base64 = base64.b64encode(
            bg_path.read_bytes()
        ).decode()

        bg_url = f"data:image/png;base64,{bg_base64}"

    else:
        bg_url = (
            "https://images.unsplash.com/"
            "photo-1500382017468-9049fed747ef"
            "?auto=format&fit=crop&w=2000&q=85"
        )

    # Authentication styling
    st.markdown(f"""
    <style>

    

    /* Page background */

    /* Layer 1: Entire browser/page background */
    .stApp {{
        background: #91E99B !important;
    }}

   /* Let Streamlit's main content use the full browser width */
    [data-testid="stMainBlockContainer"] {{
        max-width: 100% !important;
        width: 100% !important;

        padding-top: 16px !important;
        padding-left: 16px !important;
        padding-right: 16px !important;
        padding-bottom: 0px !important;

        box-sizing: border-box !important;
    }}

    /* Layer 2: Image background */
    div.st-key-auth-image-layer {{
        width: 100% !important;
        height: calc(100vh - 100px) !important;
        
        box-sizing: border-box !important;
        margin-top: 35px !important;
        margin-bottom: 0 !important;

        background-image: url("{bg_url}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;

        border-radius: 20px !important;
        
    }}

    /* Layer 3: Authentication card */
   div.st-key-auth-card {{
        background: rgba(255, 255, 255, 0.50) !important;
        backdrop-filter: blur(8px);
        margin-top: 30px;

        border-radius: 22px !important;
        padding: 1.8rem 2rem !important;

        width: 100% !important;
        max-width: 370px !important;
        box-sizing: border-box !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}

    /* Brand */

    .auth-brand {{
        text-align: center;
        margin-bottom: 1.5rem;
    }}

    .auth-logo-row {{
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 10px;
    }}

    .auth-title {{
        color: #173F35;
        font-size: 31px;
        font-weight: 800;
        letter-spacing: -1px;
        margin: 0;
    }}

    .auth-subtitle {{
        color: #607267;
        font-size: 13px;
        font-weight: 500;
        margin-top: 8px;
        line-height: 1.6;
    }}

    /* Login / Register selector */

    div[data-testid="stRadio"] input[type="radio"] {{
        accent-color: #246B50 !important;
    }}

    div[data-testid="stRadio"] label {{
        color: #344B40 !important;
        font-weight: 600 !important;
    }}

    /* Form headings */

    .form-heading {{
        color: #333333;
        font-size: 22px;
        font-weight: 750;
        margin-top: 0.7rem;
        margin-bottom: 3px;
    }}

    .form-subtext {{
        color: #333333;
        font-size: 13px;
        margin-bottom: 1rem;
    }}

    /* Input labels */

    [data-testid="stTextInput"] label {{
        color: #344B40 !important;
        font-size: 13px !important;
        font-weight: 650 !important;
    }}

    /* Input fields */

    [data-testid="stTextInput"] input {{
        background: #FFFFFF !important;
        color: #263B30 !important;

        border: 1px solid #D8E2D8 !important;
        border-radius: 10px !important;

        min-height: 44px;
        font-size: 14px !important;
    }}

    [data-testid="stTextInput"] input:focus {{
        border-color: #246B50 !important;
        box-shadow: 0 0 0 2px rgba(36, 107, 80, 0.12) !important;
    }}

    /* Primary buttons */

    div.stButton > button {{
        background: #246B50 !important;
        color: #FFFFFF !important;

        border: none !important;
        border-radius: 10px !important;

        min-height: 46px;
        font-size: 14px !important;
        font-weight: 700 !important;

        box-shadow: 0 5px 14px rgba(36, 107, 80, 0.18);
        transition: all 0.2s ease;
    }}

    div.stButton > button:hover {{
        background: #173F35 !important;
        color: #FFFFFF !important;

        transform: translateY(-1px);
        box-shadow: 0 7px 18px rgba(23, 63, 53, 0.22);
    }}

    /* Card footer */

    .auth-card-footer {{
        color: #718076;
        font-size: 11px;
        text-align: center;
        margin-top: 1.2rem;
    }}

    /* Bottom footer */

    .auth-bottom-badge {{
        color: #FFFFFF;
        text-align: center;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-top: 17px;

        text-shadow: 0 2px 5px rgba(0,0,0,0.65);
    }}

    </style>
    """, unsafe_allow_html=True)

    # Centered authentication card

    with st.container(key="auth-image-layer"):

        left, center, right = st.columns([1, 1.1, 1])
            
        with center:
             # Layer 3: Authentication card
            with st.container(border=True, key="auth-card"):
                # AgroVision branding
                                                
                st.html("""
                <div style="
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    gap: 12px;
                    margin-bottom: 15px;
                ">
                    <span style="
                        background: #246B50;
                        color: white;
                        padding: 9px;
                        border-radius: 9px;
                        font-size: 22px;
                    ">🌿</span>

                    <h1 style="
                        color: #173F35;
                        font-size: 31px;
                        font-weight: 800;
                        margin: 0;
                    ">AgroVision</h1>
                </div>

                <p style="
                    text-align: center;
                    color: #000000;
                    font-size: 13px;
                ">
                    Intelligent crop health monitoring
                </p>
                <p style="
                    text-align: center;
                    font-size: 10px;
                    margin-top: 0;
                    color: #000000;
                ">  powered by AI
                </p>
                """)            
                
                # Set the default authentication page
                if "auth_page" not in st.session_state:
                    st.session_state.auth_page = "Login"


                # LOGIN PAGE
                if st.session_state.auth_page == "Login":

                    st.markdown("""
                        <div class="form-heading">
                            Welcome back!
                        </div>

                        <div class="form-subtext">
                            Sign in to access your crop health dashboard.
                        </div>
                    """, unsafe_allow_html=True)

                    email = st.text_input(
                        "Email Address",
                        placeholder="name@example.com"
                    )

                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password"
                    )

                    
                    if st.button("Sign In →", use_container_width=True):

                        if not email or not password:
                            st.error("Please enter your email and password.")

                        else:
                            try:
                                response = httpx.post(
                                    f"{API_BASE_URL}/api/v1/auth/login",
                                    data={
                                        "username": email,
                                        "password": password
                                    },
                                    timeout=10.0
                                )

                                if response.status_code == 200:
                                    token_data = response.json()

                                    st.session_state.access_token = token_data["access_token"]
                                    st.session_state.authenticated = True

                                    st.success("Login successful!")
                                    st.rerun()

                                else:
                                    st.error("Invalid email or password.")

                            except httpx.RequestError:
                                st.error("Unable to connect to the server. Please try again.")


                    # Signup navigation
                    st.markdown(
                        "<div class='auth-signup-text'>Don't have an account?</div>",
                        unsafe_allow_html=True
                    )

                    if st.button("Sign up"):
                        st.session_state.auth_page = "Register"
                        st.rerun()


                # REGISTRATION PAGE
                else:

                    st.markdown("""
                        <div class="form-heading">
                            Create your account 🪴
                        </div>

                        <div class="form-subtext">
                            Get started with AI-powered crop health monitoring.
                        </div>
                    """, unsafe_allow_html=True)

                    full_name = st.text_input(
                        "Full Name",
                        placeholder="Enter your full name"
                    )

                    email = st.text_input(
                        "Email Address",
                        placeholder="name@example.com"
                    )

                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="At least 8 characters"
                    )

                    confirm_password = st.text_input(
                        "Confirm Password",
                        type="password",
                        placeholder="Re-enter your password"
                    )

                    if st.button(
                        "Create Account →",
                        use_container_width=True
                    ):

                        # Basic frontend validation
                        if not full_name.strip() or not email.strip() or not password:
                            st.warning("Please fill in all the required fields.")

                        elif password != confirm_password:
                            st.error("Passwords do not match.")

                        else:
                            try:
                                response = httpx.post(
                                    f"{API_BASE_URL}/api/v1/auth/register",
                                    json={
                                        "full_name": full_name.strip(),
                                        "email": email.strip(),
                                        "password": password
                                    },
                                    timeout=10.0
                                )

                                if response.status_code in (200, 201):
                                    st.success("Account created successfully!")

                                    st.session_state.auth_page = "Login"
                                    st.rerun()

                                else:
                                    try:
                                        error_message = response.json().get(
                                            "detail", "Registration failed."
                                        )
                                    except ValueError:
                                        error_message = "Registration failed. Please try again."

                                    st.error(str(error_message))

                            except httpx.ConnectError:
                                st.error("Could not connect to AgroVision server.")

                            except httpx.TimeoutException:
                                st.error("The server took too long to respond.")

                            except httpx.RequestError:
                                st.error("Something went wrong. Please try again.")

                    # Login navigation
                    st.markdown(
                        "<div class='auth-signup-text'>Already have an account?</div>",
                        unsafe_allow_html=True
                    )

                    if st.button("Login"):
                        st.session_state.auth_page = "Login"
                        st.rerun()

            st.markdown("""
                <div class="auth-bottom-badge">
                    AGROVISION · AI-POWERED CROP HEALTH PLATFORM
                </div>
            """, unsafe_allow_html=True)

    st.stop()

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