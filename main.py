import streamlit as st
import pandas as pd
import pickle

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# LOAD MODEL AND SCALER
# =========================================================

@st.cache_resource
def load_model():
    with open("knn_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


model, scaler = load_model()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background:
        radial-gradient(circle at 85% 30%, rgba(255, 0, 50, 0.15), transparent 28%),
        radial-gradient(circle at 10% 80%, rgba(180, 0, 30, 0.12), transparent 25%),
        linear-gradient(135deg, #030303 0%, #080808 50%, #120004 100%);
    color: #ffffff;
}

/* HIDE STREAMLIT DEFAULT ELEMENTS */
#MainMenu, footer, header {
    visibility: hidden;
}

/* GLOWING HEART BACKGROUND */
.heart-background {
    position: fixed; right: 4%; top: 15%; width: 330px; height: 330px; z-index: 0; opacity: 0.18; pointer-events: none;
}

.heart {
    position: absolute; width: 170px; height: 170px; background: #ff003c; transform: rotate(-45deg); left: 80px; top: 70px;
    box-shadow: 0 0 25px #ff003c, 0 0 60px rgba(255, 0, 60, 0.8), 0 0 120px rgba(255, 0, 60, 0.5);
    animation: heartGlow 2.5s infinite alternate;
}

.heart::before, .heart::after {
    content: ""; position: absolute; width: 170px; height: 170px; background: #ff003c; border-radius: 50%;
}

.heart::before { top: -85px; left: 0; }
.heart::after { top: 0; left: 85px; }

@keyframes heartGlow {
    from { filter: brightness(0.7); opacity: 0.5; }
    to { filter: brightness(1.5); opacity: 0.9; }
}

/* ECG LINE */
.ecg {
    position: fixed; right: 1%; top: 46%; width: 430px; height: 100px; z-index: 0; opacity: 0.18; pointer-events: none;
}

.ecg svg { width: 100%; height: 100%; }
.ecg path {
    fill: none; stroke: #ff1744; stroke-width: 3;
    filter: drop-shadow(0 0 5px #ff1744) drop-shadow(0 0 15px #ff1744);
}

/* HEADER */
.main-header { position: relative; z-index: 2; text-align: center; padding: 20px 0 10px 0; }
.main-title {
    font-size: 42px; font-weight: 800; letter-spacing: 1px;
    background: linear-gradient(90deg, #ffffff, #ff1744, #ff4d6d, #ffffff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-shadow: 0 0 15px rgba(255, 0, 60, 0.4);
}
.subtitle { color: #aaaaaa; font-size: 16px; margin-top: -8px; }

/* GLASS CARDS */
.glass-card {
    position: relative; z-index: 2;
    background: linear-gradient(145deg, rgba(25, 25, 25, 0.90), rgba(5, 5, 5, 0.88));
    border: 1px solid rgba(255, 30, 70, 0.45); border-radius: 22px; padding: 25px;
    box-shadow: 0 0 20px rgba(255, 0, 50, 0.12), inset 0 0 25px rgba(255, 0, 50, 0.03);
    backdrop-filter: blur(12px); margin-bottom: 20px;
}

/* SECTION HEADINGS */
.section-title { color: #ffffff; font-size: 25px; font-weight: 700; margin-bottom: 5px; }
.section-title span { color: #ff1744; }
.section-description { color: #999999; font-size: 14px; margin-bottom: 20px; }

/* STREAMLIT LABELS & INPUTS */
label { color: #dddddd !important; font-weight: 600 !important; }

div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
    background-color: rgba(15, 15, 15, 0.95) !important;
    border: 1px solid #333333 !important; border-radius: 10px !important;
    transition: all 0.25s ease;
}

div[data-baseweb="input"] > div:hover, div[data-baseweb="select"] > div:hover {
    border-color: #ff1744 !important; box-shadow: 0 0 10px rgba(255, 23, 68, 0.25);
}

/* PREDICT BUTTON */
.stButton > button {
    width: 100%; height: 55px; border-radius: 12px; border: none;
    background: linear-gradient(90deg, #b00020, #ff1744, #ff003c);
    color: white; font-size: 18px; font-weight: 700; letter-spacing: 1px;
    box-shadow: 0 0 15px rgba(255, 0, 60, 0.45); transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 20px rgba(255, 0, 60, 0.8), 0 0 40px rgba(255, 0, 60, 0.35);
    background: linear-gradient(90deg, #ff003c, #ff1744, #ff335c);
}

/* RESULT CARD */
.result-card {
    padding: 25px; border-radius: 18px; text-align: center; margin-top: 20px;
    background: linear-gradient(145deg, rgba(20,20,20,0.95), rgba(5,5,5,0.95));
    border: 1px solid rgba(255, 23, 68, 0.5); box-shadow: 0 0 20px rgba(255, 23, 68, 0.15);
}

.no-disease {
    border: 1px solid #00ff88; box-shadow: 0 0 25px rgba(0,255,136,0.18);
    background: linear-gradient(145deg, rgba(0,50,30,0.30), rgba(5,5,5,0.95));
}
.no-disease-title { color: #00ff88; font-size: 27px; font-weight: 800; }

.disease {
    border: 1px solid #ff1744; box-shadow: 0 0 30px rgba(255,23,68,0.3);
    background: linear-gradient(145deg, rgba(80,0,20,0.35), rgba(5,5,5,0.95));
}
.disease-title { color: #ff1744; font-size: 27px; font-weight: 800; }

/* MODEL INFO BOX */
.info-box {
    background: rgba(255,255,255,0.035); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px; padding: 15px; margin-top: 15px;
}
.info-title { color: #ff1744; font-size: 18px; font-weight: 700; }
.info-text { color: #bbbbbb; font-size: 14px; }

.custom-footer { position: relative; z-index: 2; text-align: center; margin-top: 30px; padding: 15px; color: #777777; font-size: 13px; }
.custom-footer span { color: #ff1744; }

.red-line { height: 1px; background: linear-gradient(90deg, transparent, #ff1744, transparent); margin: 15px 0 25px 0; }

@media (max-width: 900px) {
    .main-title { font-size: 30px; }
    .heart-background { right: -80px; opacity: 0.10; }
    .ecg { right: -100px; opacity: 0.08; }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# BACKGROUND HEART & ECG
# =========================================================

st.markdown('<div class="heart-background"><div class="heart"></div></div><div class="ecg"><svg viewBox="0 0 500 120"><path d="M0 60 L70 60 L90 60 L105 20 L120 100 L140 60 L180 60 L195 45 L210 60 L280 60 L300 60 L320 10 L340 105 L360 60 L500 60"/></svg></div>', unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown('<div class="main-header"><div class="main-title">❤️ Heart Disease Prediction</div><div class="subtitle">Your Health • Our Priority • Powered by Machine Learning</div></div>', unsafe_allow_html=True)

st.markdown('<div class="red-line"></div>', unsafe_allow_html=True)


# =========================================================
# MAIN LAYOUT
# =========================================================

left, right = st.columns([1.65, 1], gap="large")


# =========================================================
# LEFT SIDE - INPUT FORM
# =========================================================

with left:

    st.markdown('<div class="glass-card"><div class="section-title">🧑‍⚕️ <span>Patient Details</span></div><div class="section-description">Enter the patient\'s information to predict the possibility of heart disease.</div></div>', unsafe_allow_html=True)

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=50, step=1)

        with col2:
            sex_label = st.selectbox("Sex", ["Male", "Female"])

        col1, col2 = st.columns(2)

        with col1:
            cp_label = st.selectbox("Chest Pain Type (cp)", ["Typical Angina (0)", "Atypical Angina (1)", "Non-Anginal Pain (2)", "Asymptomatic (3)"])

        with col2:
            trestbps = st.number_input("Resting Blood Pressure (trestbps)", min_value=50, max_value=250, value=120, step=1)

        col1, col2 = st.columns(2)

        with col1:
            restecg_label = st.selectbox("Resting ECG (restecg)", ["Normal (0)", "ST-T Wave Abnormality (1)", "Left Ventricular Hypertrophy (2)"])

        with col2:
            thalach = st.number_input("Maximum Heart Rate (thalach)", min_value=50, max_value=250, value=150, step=1)

        col1, col2 = st.columns(2)

        with col1:
            exang_label = st.selectbox("Exercise Induced Angina (exang)", ["No (0)", "Yes (1)"])

        with col2:
            oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

        col1, col2 = st.columns(2)

        with col1:
            slope_label = st.selectbox("Slope", ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])

        with col2:
            ca = st.number_input("Number of Major Vessels (ca)", min_value=0, max_value=4, value=0, step=1)

        thal_label = st.selectbox("Thalassemia (thal)", ["Normal (0)", "Fixed Defect (1)", "Reversible Defect (2)", "Other (3)"])

        st.write("")

        predict_button = st.form_submit_button("❤️  PREDICT HEART DISEASE")


# =========================================================
# RIGHT SIDE - RESULT
# =========================================================

with right:

    st.markdown('<div class="glass-card"><div class="section-title">❤️ <span>Prediction Result</span></div><div class="section-description">K-Nearest Neighbors classification result</div></div>', unsafe_allow_html=True)

    if predict_button:

        sex = 1 if sex_label == "Male" else 0
        cp = int(cp_label.split("(")[1].replace(")", ""))
        restecg = int(restecg_label.split("(")[1].replace(")", ""))
        exang = int(exang_label.split("(")[1].replace(")", ""))
        slope = int(slope_label.split("(")[1].replace(")", ""))
        thal = int(thal_label.split("(")[1].replace(")", ""))

        input_data = pd.DataFrame(
            [[age, sex, cp, trestbps, restecg, thalach, exang, oldpeak, slope, ca, thal]],
            columns=["age", "sex", "cp", "trestbps", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        )

        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0]
        confidence = probability[prediction] * 100

        if prediction == 1:
            st.markdown(f'<div class="result-card disease"><div style="font-size:45px;">❤️</div><div class="disease-title">Heart Disease Detected</div><p style="color:#cccccc;">The model predicts a possibility of heart disease.</p><div style="margin-top:15px;font-size:16px;color:#ff9aaa;">Model Confidence</div><div style="font-size:32px;font-weight:800;color:#ff1744;">{confidence:.2f}%</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card no-disease"><div style="font-size:45px;">💚</div><div class="no-disease-title">No Heart Disease Detected</div><p style="color:#cccccc;">The model predicts a lower possibility of heart disease.</p><div style="margin-top:15px;font-size:16px;color:#aaaaaa;">Model Confidence</div><div style="font-size:32px;font-weight:800;color:#00ff88;">{confidence:.2f}%</div></div>', unsafe_allow_html=True)

    else:
        st.markdown('<div class="result-card"><div style="font-size:55px;margin-bottom:10px;">🫀</div><div style="color:#aaaaaa;font-size:16px;">Enter patient details and click <b style="color:#ff1744;">Predict</b> to see the result.</div></div>', unsafe_allow_html=True)


    # =====================================================
    # MODEL INFORMATION
    # =====================================================

    st.markdown('<div class="info-box"><div class="info-title">🤖 Model Information</div><br><div class="info-text"><b>Algorithm:</b> K-Nearest Neighbors (KNN)</div><div class="info-text"><b>Best K Value:</b> 5</div><div class="info-text"><b>Test Accuracy:</b> 87%</div><div class="info-text"><b>Features Used:</b> 11</div><div class="info-text"><b>Scaling:</b> StandardScaler</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="info-box"><div class="info-title">⚠️ Important</div><div class="info-text">This application is an educational machine-learning project. It is not a medical diagnosis tool. Please consult a qualified healthcare professional for medical advice.</div></div>', unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown('<div class="custom-footer">Made with <span>❤️</span> using <span>Python • Streamlit • Scikit-learn</span><br><br>Healthy Heart <span>♥</span> Happy Life</div>', unsafe_allow_html=True)
st.markdown('<div class="custom-footer">Made By <span>😋</span><span>Hitesh Jadav</span></div>', unsafe_allow_html=True)