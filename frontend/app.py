import streamlit as st
import hashlib
import httpx
import textwrap

import base64
from pathlib import Path

from datetime import datetime, timezone

from recommendations import (
    get_recommendation,
    get_healthy_recommendation,
)
from api_helpers import (
    classify_screening_outcome,
    format_login_error,
    format_registration_error,
    get_api_base_url,
    parse_prediction_response,
)

API_BASE_URL = get_api_base_url()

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

if "total_screenings" not in st.session_state:
    st.session_state.total_screenings = 0

if "healthy_crops" not in st.session_state:
    st.session_state.healthy_crops = 0

if "diseases_detected" not in st.session_state:
    st.session_state.diseases_detected = 0

if "screening_history" not in st.session_state:
    st.session_state.screening_history = []

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "Login"

if "confirm_clear_history" not in st.session_state:
    st.session_state.confirm_clear_history = False

if "auth_notice" not in st.session_state:
    st.session_state.auth_notice = None

# -------------------------
# 2. Custom styling
# -------------------------
st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #f5f7f2;
    color: #173f35;
}

[data-testid="stHeader"] {
    background-color: #f5f7f2;
}

[data-testid="stSidebar"] {
    background-color: #173f35;
}

[data-testid="stSidebar"] * {
    color: #f4f7f2;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] h5,
[data-testid="stMain"] h6,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] label {
    color: #173f35;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: #4f5f56;
}

[data-testid="stMain"] [data-testid="stMetricLabel"],
[data-testid="stMain"] [data-testid="stMetricLabel"] p {
    color: #4f5f56;
}

[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] [data-testid="stMetricValue"] div {
    color: #173f35;
}

[data-testid="stMain"] [data-testid="stAlert"] p {
    color: #173f35;
}

[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff;
    border: 1px dashed #9cb5a8;
    color: #173f35;
}

[data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stMain"] [data-testid="stFileUploaderFile"] small {
    color: #4f5f56;
}

[data-testid="stMain"] [data-testid="stFileUploaderFile"],
[data-testid="stMain"] [data-testid="stFileUploaderFileName"] {
    color: #173f35;
}

[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button {
    background-color: #246b50;
    color: #ffffff;
    border: none;
}

[data-testid="stMain"] [data-baseweb="input"] {
    background-color: #ffffff;
    border: 1px solid #cfd9d2;
    border-radius: 8px;
}

[data-testid="stMain"] [data-baseweb="input"] input {
    color: #173f35;
    -webkit-text-fill-color: #173f35;
}

[data-testid="stMain"] [data-baseweb="select"] > div {
    background-color: #ffffff;
    border: 1px solid #cfd9d2;
    color: #173f35;
}

[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] svg {
    color: #173f35;
    fill: #173f35;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #173f35;
}

.subtitle {
    font-size: 16px;
    color: #4a5a51;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4eae2;
    min-height: 135px;
}

.info-label {
    color: #4f5f56;
    font-size: 14px;
    font-weight: 500;
}

.info-value {
    font-size: 28px;
    font-weight: 700;
    color: #173f35;
    margin-top: 8px;
}

.info-note {
    font-size: 13px;
    color: #55665d;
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

div.stButton > button p,
div.stButton > button span {
    color: white;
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

def go_to_screening_history():
    st.session_state.navigation = "Screening History"

def analyze_crop_image(image_bytes, filename, content_type):

    headers = {
        "Authorization": f"Bearer {st.session_state.access_token}"
    }

    files = {
        "file": (
            filename,
            image_bytes,
            content_type
        )
    }

    response = httpx.post(
        f"{API_BASE_URL}/api/v1/predictions/predict",
        headers=headers,
        files=files,
        timeout=60.0
    )

    return parse_prediction_response(response)


def get_current_user():

    headers = {
        "Authorization": f"Bearer {st.session_state.access_token}"
    }

    response = httpx.get(
        f"{API_BASE_URL}/api/v1/auth/me",
        headers=headers,
        timeout=10.0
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

                    if st.session_state.auth_notice:
                        st.error(st.session_state.auth_notice)
                        st.session_state.auth_notice = None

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

                                    try:
                                        st.session_state.user = get_current_user()

                                        st.session_state.authenticated = True
                                        st.success("Login successful!")
                                        st.rerun()

                                    except httpx.HTTPError:
                                        st.session_state.access_token = None
                                        st.session_state.user = None

                                        st.error(
                                            "Login successful, but we couldn't retrieve your account details. "
                                            "Please try again."
                                        )

                                else:
                                    st.error(format_login_error(response))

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
                                    st.error(format_registration_error(response))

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

    if st.button("Logout", use_container_width=True):

        st.session_state.authenticated = False
        st.session_state.access_token = None
        st.session_state.user = None
        st.session_state.auth_page = "Login"
        st.session_state.total_screenings = 0
        st.session_state.healthy_crops = 0
        st.session_state.diseases_detected = 0
        st.session_state.screening_history = []
        st.rerun()


    st.divider()
    st.caption("Crop health intelligence")
    st.caption("Version 0.1. Development")

# -------------------------
# 4. Dashboard page
# -------------------------
if selected_page == "Dashboard":

    user = st.session_state.user

    st.title(f"Welcome back, {user.get('full_name', 'User')}! 🌿")
    # Welcome section
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #173f35, #2d7155);
            padding: 32px;
            border-radius: 18px;
            margin-bottom: 25px;
        ">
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
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Total Screenings</div>
            <div class="info-value">{st.session_state.total_screenings}</div>
            <div class="info-note">Total images analyzed</div>
        </div>
        """, unsafe_allow_html=True)


    with col2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Healthy Crops</div>
            <div class="info-value">{st.session_state.healthy_crops}</div>
            <div class="info-note">Healthy results identified</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Diseases Detected</div>
            <div class="info-value">{st.session_state.diseases_detected}</div>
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

        if st.button(
            "View Screening History →",
            key="view_screening_history",
            use_container_width=True,
            on_click=go_to_screening_history
        ):
            pass


    st.write("")
    st.write("")

    # Recent Activity
    st.markdown(
        '<div class="section-title">Recent Activity</div>',
        unsafe_allow_html=True
    )

    recent_activity = st.session_state.screening_history

    if not recent_activity:
        st.info(
            "No screening activity yet. Start your first crop screening "
            "to see results here."
        )

    else:
        # Show the 3 most recent screenings
        for activity in recent_activity[-3:][::-1]:

            outcome = classify_screening_outcome(activity)
            if outcome == "HEALTHY":
                status_label = "Healthy"
                status_color = "#246B50"
                status_background = "#E8F3EA"

            elif outcome == "DISEASED":
                status_label = "Disease Detected"
                status_color = "#B4533C"
                status_background = "#FCEDE8"

            else:
                status_label = "Review Required"
                status_color = "#6979B8"
                status_background = "#EDF0FA"

            st.html(textwrap.dedent(f"""
                <div style="
                    background: #FFFFFF;
                    border: 1px solid #E2E9E1;
                    border-left: 5px solid {status_color};
                    border-radius: 14px;
                    padding: 16px 20px;
                    margin: 10px 0 14px 0;
                    box-shadow: 0 3px 10px rgba(23, 63, 53, 0.05);
                ">
                    <div style="
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        gap: 12px;
                        flex-wrap: wrap;
                    ">
                        <div>
                            <div style="
                                color: #244C3D;
                                font-size: 16px;
                                font-weight: 700;
                            ">
                                {activity["crop"]}
                            </div>
                            <div style="
                                color: #728076;
                                font-size: 13px;
                                margin-top: 5px;
                            ">
                                {activity["disease"]}
                            </div>
                        </div>

                        <span style="
                            background: {status_background};
                            color: {status_color};
                            padding: 6px 12px;
                            border-radius: 20px;
                            font-size: 12px;
                            font-weight: 700;
                        ">
                            {status_label}
                        </span>
                    </div>

                    <div style="
                        display: flex;
                        justify-content: space-between;
                        gap: 12px;
                        flex-wrap: wrap;
                        margin-top: 14px;
                        padding-top: 12px;
                        border-top: 1px solid #EDF0ED;
                        color: #78847C;
                        font-size: 12px;
                    ">
                        <span>{activity["date"]}</span>
                        <span>Confidence: {activity["confidence"] * 100:.2f}%</span>
                    </div>
                </div>
            """))

        if len(recent_activity) > 3:
            if st.button(
                "View All Activity →",
                key="view_all_recent_activity",
                use_container_width=True,
                on_click=go_to_screening_history
            ):
                pass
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
            type=["jpg", "jpeg", "png", "webp", "bmp"],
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

        st.caption("Supported formats: JPG, JPEG, PNG, WEBP, BMP")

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
                    result, error_info = analyze_crop_image(
                        image_bytes,
                        uploaded_image.name,
                        uploaded_image.type or "application/octet-stream",
                    )

                    if error_info is not None:
                        if error_info.get("auth_expired"):
                            st.session_state.authenticated = False
                            st.session_state.auth_page = "Login"
                            st.session_state.access_token = None
                            st.session_state.user = None
                            st.session_state.analysis_result = None
                            st.session_state.show_demo_result = False
                            st.session_state.auth_notice = error_info["message"]
                            st.rerun()
                        elif error_info.get("kind") == "warning":
                            st.warning(error_info["message"])
                        else:
                            st.error(error_info["message"])
                    elif result is not None:
                        st.session_state.total_screenings += 1

                        outcome = classify_screening_outcome(result)
                        if outcome == "HEALTHY":
                            st.session_state.healthy_crops += 1
                        elif outcome == "DISEASED":
                            st.session_state.diseases_detected += 1

                        st.session_state.screening_history.append({
                            "date": datetime.now(timezone.utc).strftime("%d %b %Y, %I:%M %p UTC"),
                            "crop": result.get("crop", "Unknown"),
                            "disease": result.get("disease", "Unknown"),
                            "confidence": result.get("confidence", 0),
                            "status": result.get("status", "Unknown"),
                            "is_abstained": result.get("is_abstained", False),
                            "is_healthy": result.get("is_healthy"),
                        })

                        st.session_state.analysis_result = result
                        st.session_state.show_demo_result = True

                except httpx.TimeoutException:
                    st.error("The analysis request timed out. Please try again.")
                except httpx.ConnectError:
                    st.error("Unable to connect to the prediction server. Please verify the backend is running.")
                except httpx.RequestError:
                    st.error("A network error occurred while communicating with the server. Please try again.")
                except httpx.HTTPError:
                    st.error("The prediction request failed. Please try again.")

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

            canonical_class = result.get("canonical_class", "")
            recommendation = get_recommendation(canonical_class)

            healthy_recommendation = None

            if result.get("is_healthy") is True:
                healthy_recommendation = get_healthy_recommendation()

            is_healthy = result.get("is_healthy")
            display_name = result.get("display_name", "Unknown")
            crop_name = result.get("crop", "Unknown")

            if is_healthy is True:
                result_color = "#246B50"
                result_background = "#E8F3EA"
                result_label = "HEALTHY CROP"
                result_icon = "✓"
                result_message = "No disease detected in this assessment."

            else:
                result_color = "#B4533C"
                result_background = "#FCEDE8"
                result_label = "DISEASE DETECTED"
                result_icon = "!"
                result_message = "A possible crop disease has been identified."

            st.html(textwrap.dedent(f"""
            <div style="
                background: {result_background};
                border: 1px solid {result_color}40;
                border-left: 5px solid {result_color};
                border-radius: 16px;
                padding: 24px;
                margin: 12px 0;
            ">
                <div style="
                    color: {result_color};
                    font-size: 12px;
                    font-weight: 700;
                    letter-spacing: 1.2px;
                ">
                    {result_icon} {result_label}
                </div>

                <h2 style="
                    color: #173f35;
                    margin: 12px 0 5px 0;
                ">
                    {display_name}
                </h2>

                <p style="
                    color: #728076;
                    margin: 0;
                ">
                    Crop: {crop_name}
                </p>

                <p style="
                    color: #52665A;
                    margin: 14px 0 0 0;
                    font-size: 14px;
                ">
                    {result_message}
                </p>
            </div>
            """))




            confidence = float(result.get("confidence", 0))
            confidence = max(0.0, min(confidence, 1.0))

            confidence_percentage = confidence * 100

            st.write("")

            st.html(textwrap.dedent(f"""
                <div style="
                    background: #EDF0FA;
                    border: 1px solid #D8DDF0;
                    border-left: 5px solid #6979B8;
                    border-radius: 16px;
                    padding: 22px 24px;
                    margin: 12px 0 18px 0;
                    box-shadow: 0 3px 12px rgba(49, 61, 105, 0.07);
                ">
                    <div style="
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        gap: 12px;
                        margin-bottom: 16px;
                    ">
                        <span style="
                            color: #46578F;
                            font-size: 16px;
                            font-weight: 700;
                        ">
                            Prediction Confidence
                        </span>

                        <span style="
                            color: #46578F;
                            font-size: 21px;
                            font-weight: 750;
                        ">
                            {confidence_percentage:.2f}%
                        </span>
                    </div>

                    <div style="
                        width: 100%;
                        height: 12px;
                        background: #D9DEEF;
                        border-radius: 20px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {confidence_percentage}%;
                            height: 100%;
                            background: #6979B8;
                            border-radius: 20px;
                        "></div>
                    </div>

                    <p style="
                        color: #697494;
                        font-size: 12px;
                        margin: 12px 0 0 0;
                    ">
                        Model confidence for the predicted class.
                    </p>
                </div>
            """))


            col1, col2 = st.columns(2, gap="medium")

            with col1:
                health_status = (
                    "Healthy" if result.get("is_healthy") is True
                    else "Diseased"
                )

                health_color = "#397A68" if result.get("is_healthy") is True else "#B45F50"
                health_background = "#EAF3EF" if result.get("is_healthy") is True else "#F9ECE8"

                st.html(textwrap.dedent(f"""
                    <div style="
                        background: {health_background};
                        border: 1px solid {health_color}40;
                        border-left: 5px solid {health_color};
                        border-radius: 14px;
                        padding: 20px;
                        min-height: 105px;
                        box-shadow: 0 3px 10px rgba(40, 60, 50, 0.05);
                    ">
                        <div style="
                            color: #68776F;
                            font-size: 13px;
                            font-weight: 600;
                            margin-bottom: 12px;
                        ">
                            Crop Health
                        </div>
                        <div style="
                            color: {health_color};
                            font-size: 22px;
                            font-weight: 750;
                        ">
                            {health_status}
                        </div>
                    </div>
                """))

            with col2:
                st.html(textwrap.dedent("""
                    <div style="
                        background: #EDF0FA;
                        border: 1px solid #D8DDF0;
                        border-left: 5px solid #6979B8;
                        border-radius: 14px;
                        padding: 20px;
                        min-height: 105px;
                        box-shadow: 0 3px 10px rgba(49, 61, 105, 0.05);
                    ">
                        <div style="
                            color: #697494;
                            font-size: 13px;
                            font-weight: 600;
                            margin-bottom: 12px;
                        ">
                            Prediction Status
                        </div>
                        <div style="
                            color: #46578F;
                            font-size: 22px;
                            font-weight: 750;
                        ">
                            Available
                        </div>
                    </div>
                """))



            st.markdown("### Recommended Actions")


            def render_recommendation_card(title, content, icon, background):

                items_html = "".join(
                    f'<li style="margin-bottom: 9px; color: #52665A;">{item}</li>'
                    for item in content
                ) if isinstance(content, list) else (
                    f'<p style="color: #52665A; margin: 0; line-height: 1.7;">'
                    f'{content}</p>'
                )

                content_html = (
                    f'<ul style="padding-left: 21px; margin: 0; line-height: 1.7;">'
                    f'{items_html}</ul>'
                    if isinstance(content, list)
                    else items_html
                )

                st.html(textwrap.dedent(f"""
                    <div style="
                        background: {background};
                        border: 1px solid #D5E5D4;
                        border-left: 5px solid #246B50;
                        border-radius: 14px;
                        padding: 20px 22px;
                        margin: 10px 0 16px 0;
                        box-shadow: 0 3px 12px rgba(23, 63, 53, 0.06);
                    ">
                        <div style="
                            color: #246B50;
                            font-size: 15px;
                            font-weight: 700;
                            margin-bottom: 12px;
                        ">
                            {icon} {title}
                        </div>

                        {content_html}

                    </div>
                """))


            # Healthy crop recommendations

            if healthy_recommendation:

                render_recommendation_card(
                    "Crop Health Overview",
                    healthy_recommendation["overview"],
                    "🌿",
                    "#E8F1E8"
                )

                render_recommendation_card(
                    "Routine Crop Care",
                    healthy_recommendation["actions"],
                    "📋",
                    "#F5F2E8"
                )

                render_recommendation_card(
                    "Prevention",
                    healthy_recommendation["prevention"],
                    "🛡️",
                    "#E5F3ED"
                )

                st.caption(
                    "A healthy screening result does not guarantee that a crop "
                    "is disease-free. Continue regular monitoring."
                )


            # Disease-specific recommendations

            elif recommendation:

                render_recommendation_card(
                    "About this disease",
                    recommendation["overview"],
                    "🔍",
                    "#E8F1E8"
                )

                render_recommendation_card(
                    "What you should do",
                    recommendation["actions"],
                    "📋",
                    "#F5F2E8"
                )

                render_recommendation_card(
                    "Prevention",
                    recommendation["prevention"],
                    "🛡️",
                    "#E5F3ED"
                )

                st.caption(
                    "These recommendations are general guidance. "
                    "Confirm the diagnosis with a qualified agricultural expert "
                    "before taking treatment decisions."
                )


            # Fallback

            else:

                st.info(
                    "Recommendations for this prediction are not available yet. "
                    "Please consult an agricultural expert."
                )



            # Top predictions

            st.markdown("### Top Predictions")

            for index, candidate in enumerate(
                result.get("top_candidates", []), start=1
            ):
                candidate_confidence = float(
                    candidate.get("confidence", 0)
                )

                candidate_confidence = max(
                    0.0, min(candidate_confidence, 1.0)
                )

                candidate_name = candidate.get(
                    "display_name", "Unknown"
                )

                confidence_percentage = candidate_confidence * 100

                if index == 1:
                    card_background = "#E8F3EA"
                    accent_color = "#246B50"
                else:
                    card_background = "#F3F6F1"
                    accent_color = "#789681"

                st.html(textwrap.dedent(f"""
                    <div style="
                        background: {card_background};
                        border: 1px solid #D5E5D4;
                        border-left: 5px solid {accent_color};
                        border-radius: 14px;
                        padding: 17px 20px;
                        margin: 10px 0 14px 0;
                        box-shadow: 0 3px 10px rgba(23, 63, 53, 0.05);
                    ">

                        <div style="
                            display: flex;
                            justify-content: space-between;
                            align-items: center;
                            gap: 12px;
                            margin-bottom: 14px;
                        ">

                            <div style="
                                color: #244C3D;
                                font-size: 14px;
                                font-weight: 650;
                            ">
                                <span style="
                                    color: {accent_color};
                                    margin-right: 7px;
                                ">
                                    #{index}
                                </span>
                                {candidate_name}
                            </div>

                            <div style="
                                color: {accent_color};
                                font-size: 15px;
                                font-weight: 750;
                                white-space: nowrap;
                            ">
                                {confidence_percentage:.2f}%
                            </div>

                        </div>

                        <div style="
                            width: 100%;
                            height: 9px;
                            background: #DCE7DC;
                            border-radius: 20px;
                            overflow: hidden;
                        ">
                            <div style="
                                width: {confidence_percentage}%;
                                height: 100%;
                                background: {accent_color};
                                border-radius: 20px;
                            "></div>
                        </div>

                    </div>
                """))

            # Additional Prediction Information


            # Additional Prediction Information

            st.write("")

            with st.expander("🔍 View Technical Analysis Details"):

                validation = result.get("validation_details", {})
                leaf_info = validation.get("leaf_presence_heuristic", {})

                # 1. Prediction Metadata
                st.markdown("#### Prediction Metadata")

                col1, col2 = st.columns(2, gap="medium")

                with col1:
                    st.html(textwrap.dedent(f"""
                        <div style="
                            background: #EDF0FA;
                            border: 1px solid #D8DDF0;
                            border-radius: 12px;
                            padding: 16px;
                            margin-bottom: 12px;
                        ">
                            <p style="color: #697494; font-size: 12px; margin: 0 0 7px 0;">
                                Class Index
                            </p>
                            <p style="color: #46578F; font-size: 21px; font-weight: 700; margin: 0;">
                                {result.get('class_index', 'N/A')}
                            </p>
                        </div>

                        <div style="
                            background: #EDF0FA;
                            border: 1px solid #D8DDF0;
                            border-radius: 12px;
                            padding: 16px;
                            margin-bottom: 12px;
                        ">
                            <p style="color: #697494; font-size: 12px; margin: 0 0 7px 0;">
                                Abstention Threshold
                            </p>
                            <p style="color: #46578F; font-size: 21px; font-weight: 700; margin: 0;">
                                {result.get('abstain_threshold', 'N/A')}
                            </p>
                        </div>
                    """))

                with col2:
                    st.html(textwrap.dedent(f"""
                        <div style="
                            background: #EDF0FA;
                            border: 1px solid #D8DDF0;
                            border-radius: 12px;
                            padding: 16px;
                            margin-bottom: 12px;
                        ">
                            <p style="color: #697494; font-size: 12px; margin: 0 0 7px 0;">
                                Temperature Applied
                            </p>
                            <p style="color: #46578F; font-size: 21px; font-weight: 700; margin: 0;">
                                {result.get('temperature_applied', 'N/A')}
                            </p>
                        </div>
                    """))

                st.html(textwrap.dedent(f"""
                    <div style="
                        background: #F3F4F9;
                        border: 1px solid #E0E3ED;
                        border-radius: 12px;
                        padding: 14px 16px;
                        margin: 0 0 12px 0;
                    ">
                        <p style="color: #697494; font-size: 12px; margin: 0 0 5px 0;">
                            Canonical Class
                        </p>
                        <p style="
                            color: #46578F;
                            font-size: 13px;
                            font-weight: 600;
                            overflow-wrap: anywhere;
                            margin: 0;
                        ">
                            {result.get('canonical_class', 'N/A')}
                        </p>
                    </div>
                """))

                if result.get("message"):
                    st.caption(result.get("message"))

                st.divider()

                # 2. Image Quality
                st.markdown("#### 🖼️ Image Quality")

                if validation:

                    col1, col2, col3 = st.columns(3, gap="small")

                    with col1:
                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: #EAF3F1;
                                border: 1px solid #D3E5DF;
                                border-radius: 12px;
                                padding: 14px 10px;
                                text-align: center;
                            ">
                                <p style="color: #66877D; font-size: 11px; margin: 0 0 7px 0;">
                                    WIDTH
                                </p>
                                <p style="color: #397A68; font-size: 19px; font-weight: 700; margin: 0;">
                                    {validation.get('width', 'N/A')}
                                </p>
                                <p style="color: #66877D; font-size: 11px; margin: 4px 0 0 0;">px</p>
                            </div>
                        """))

                    with col2:
                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: #EAF3F1;
                                border: 1px solid #D3E5DF;
                                border-radius: 12px;
                                padding: 14px 10px;
                                text-align: center;
                            ">
                                <p style="color: #66877D; font-size: 11px; margin: 0 0 7px 0;">
                                    HEIGHT
                                </p>
                                <p style="color: #397A68; font-size: 19px; font-weight: 700; margin: 0;">
                                    {validation.get('height', 'N/A')}
                                </p>
                                <p style="color: #66877D; font-size: 11px; margin: 4px 0 0 0;">px</p>
                            </div>
                        """))

                    with col3:
                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: #EAF3F1;
                                border: 1px solid #D3E5DF;
                                border-radius: 12px;
                                padding: 14px 10px;
                                text-align: center;
                            ">
                                <p style="color: #66877D; font-size: 11px; margin: 0 0 7px 0;">
                                    BRIGHTNESS
                                </p>
                                <p style="color: #397A68; font-size: 19px; font-weight: 700; margin: 0;">
                                    {validation.get('mean_luminance', 'N/A')}
                                </p>
                            </div>
                        """))

                    laplacian = validation.get("laplacian_variance")

                    if laplacian is not None:

                        blur_status = (
                            "Clear" if laplacian >= 50
                            else "Potentially Blurry"
                        )

                        blur_color = "#397A68" if laplacian >= 50 else "#B47735"
                        blur_background = "#EAF3EF" if laplacian >= 50 else "#FAF1E3"

                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: {blur_background};
                                border: 1px solid {blur_color}40;
                                border-left: 4px solid {blur_color};
                                border-radius: 12px;
                                padding: 13px 16px;
                                margin-top: 12px;
                            ">
                                <p style="color: #68776F; font-size: 12px; margin: 0 0 5px 0;">
                                    Sharpness Assessment
                                </p>
                                <p style="color: {blur_color}; font-size: 16px; font-weight: 700; margin: 0;">
                                    {blur_status}
                                </p>
                                <p style="color: #78847D; font-size: 11px; margin: 5px 0 0 0;">
                                    Laplacian variance: {laplacian:.2f}
                                </p>
                            </div>
                        """))

                else:
                    st.info("Image quality information is unavailable.")

                st.divider()

                # 3. Image Composition Diagnostics
                st.markdown("#### 🌱 Image Composition Diagnostics")

                if leaf_info:

                    green_ratio = leaf_info.get("green_pixel_ratio", 0)
                    yellow_ratio = leaf_info.get("yellow_brown_pixel_ratio", 0)

                    col1, col2 = st.columns(2, gap="medium")

                    with col1:
                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: #EAF3EF;
                                border: 1px solid #D3E5DF;
                                border-radius: 12px;
                                padding: 18px;
                            ">
                                <p style="color: #66877D; font-size: 12px; margin: 0 0 8px 0;">
                                    GREEN PIXELS
                                </p>
                                <p style="color: #397A68; font-size: 23px; font-weight: 750; margin: 0;">
                                    {green_ratio * 100:.2f}%
                                </p>
                            </div>
                        """))

                    with col2:
                        st.html(textwrap.dedent(f"""
                            <div style="
                                background: #FAF1E3;
                                border: 1px solid #EBDCC0;
                                border-radius: 12px;
                                padding: 18px;
                            ">
                                <p style="color: #9A7846; font-size: 12px; margin: 0 0 8px 0;">
                                    YELLOW / BROWN PIXELS
                                </p>
                                <p style="color: #B47735; font-size: 23px; font-weight: 750; margin: 0;">
                                    {yellow_ratio * 100:.2f}%
                                </p>
                            </div>
                        """))

                    st.info(
                        leaf_info.get(
                            "note",
                            "These measurements are diagnostic only."
                        )
                    )

                else:
                    st.info("Image composition diagnostics are unavailable.")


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

    history = st.session_state.screening_history

    search_query = st.text_input(
        "Search screenings",
        placeholder="Search by crop or disease..."
    )

    status_filter = st.selectbox(
        "Filter by status",
        ["All", "Healthy", "Diseased", "Review Required"]
    )

    if search_query:
        history = [
            record for record in history
            if search_query.lower() in record["crop"].lower()
            or search_query.lower() in record["disease"].lower()
        ]

    if status_filter == "Healthy":
        history = [
            record for record in history
            if classify_screening_outcome(record) == "HEALTHY"
        ]

    elif status_filter == "Diseased":
        history = [
            record for record in history
            if classify_screening_outcome(record) == "DISEASED"
        ]

    elif status_filter == "Review Required":
        history = [
            record for record in history
            if classify_screening_outcome(record) == "REVIEW_REQUIRED"
        ]

    if not st.session_state.screening_history:
        st.info("You haven't performed any screenings yet.")

    elif not history:
        st.warning("No screenings match your search or selected filter.")

    else:
        st.markdown(f"**Total Records:** {len(history)}")

        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.confirm_clear_history = True

        if st.session_state.confirm_clear_history:

            st.warning(
                "Are you sure you want to clear all your screening history? "
                "This action cannot be undone."
            )

            col1, col2 = st.columns(2)

            with col1:
                if st.button("Yes, Clear History"):
                    st.session_state.screening_history = []
                    st.session_state.total_screenings = 0
                    st.session_state.healthy_crops = 0
                    st.session_state.diseases_detected = 0
                    st.session_state.confirm_clear_history = False
                    st.rerun()

            with col2:
                if st.button("Cancel"):
                    st.session_state.confirm_clear_history = False
                    st.rerun()
        for index, record in enumerate(reversed(history)):

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"### {record['crop']}")

                    outcome = classify_screening_outcome(record)
                    if outcome == "HEALTHY":
                        st.success("Healthy")
                    elif outcome == "DISEASED":
                        st.error(record["disease"])
                    else:
                        st.warning("Review Required")

                    st.caption(f"Screened on: {record['date']}")

                with col2:
                    confidence = record["confidence"]

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%"
                    )

# -------------------------
# 7. Profile page
# -------------------------
elif selected_page == "My Profile":

    st.subheader("Personal Information")

    user = st.session_state.user

    st.text_input(
        "Full Name",
        value=user.get("full_name", ""),
        disabled=True
    )

    st.text_input(
        "Email Address",
        value=user.get("email", ""),
        disabled=True
    )

    st.text_input(
        "Account ID",
        value=str(user.get("id", "")),
        disabled=True
    )

    st.caption(
        "Your account information is retrieved from your AgroVision account."
    )
