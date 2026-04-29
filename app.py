import streamlit as st
import pandas as pd
import pickle
import numpy as np
import base64

# 1. إعدادات الصفحة (يجب أن تكون أول سطر دائمًا)
st.set_page_config(page_title="Heart Attack Analysis", page_icon="🫀", layout="wide")

# ==========================================
# 🌟 الذاكرة الدائمة للتطبيق (Session State) 🌟
# ==========================================
# حفظ مدخلات المريض
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = {
        'age': 50, 'sex': 1, 'cp': 0, 'trtbps': 120, 'chol': 200,
        'fbs': 0, 'restecg': 0, 'thalachh': 150, 'exng': 0,
        'oldpeak': 1.0, 'slp': 1, 'ca': 0, 'thall': 2
    }

# حفظ نتيجة التوقع حتى لا تختفي عند التنقل
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

# حفظ لغة عرض التقرير (إنجليزي أو عربي)
if 'pdf_lang' not in st.session_state:
    st.session_state.pdf_lang = "EN"

# ==========================================
# 2. الدوال الأساسية (تحميل النموذج وعرض الـ PDF)
# ==========================================
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

def display_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# ==========================================
# --- القائمة الجانبية (Navigation) ---
# ==========================================
st.sidebar.title("🤖 Navigation")
page = st.sidebar.radio("Go to", ["🩺 Prediction System", "📊 Model Info", "📄 Project Report"])

# ==========================================
# الصفحة الأولى: نظام التوقع
# ==========================================
if page == "🩺 Prediction System":
    st.title("🫀 Heart Attack Prediction System")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.session_state.patient_data['age'] = st.number_input("Age", min_value=1, max_value=120, value=st.session_state.patient_data['age'])
        st.session_state.patient_data['sex'] = st.selectbox("Sex (1 = Male, 0 = Female)", [1, 0], index=[1, 0].index(st.session_state.patient_data['sex']))
        st.session_state.patient_data['cp'] = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3], index=[0, 1, 2, 3].index(st.session_state.patient_data['cp']))
        st.session_state.patient_data['trtbps'] = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=st.session_state.patient_data['trtbps'])
        st.session_state.patient_data['chol'] = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=st.session_state.patient_data['chol'])
        st.session_state.patient_data['fbs'] = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [1, 0], index=[1, 0].index(st.session_state.patient_data['fbs']))
        st.session_state.patient_data['restecg'] = st.selectbox("Resting Electrocardiographic Results (0-2)", [0, 1, 2], index=[0, 1, 2].index(st.session_state.patient_data['restecg']))

    with col2:
        st.session_state.patient_data['thalachh'] = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=250, value=st.session_state.patient_data['thalachh'])
        st.session_state.patient_data['exng'] = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [1, 0], index=[1, 0].index(st.session_state.patient_data['exng']))
        st.session_state.patient_data['oldpeak'] = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=float(st.session_state.patient_data['oldpeak']))
        st.session_state.patient_data['slp'] = st.selectbox("Slope of the Peak Exercise ST Segment (0-2)", [0, 1, 2], index=[0, 1, 2].index(st.session_state.patient_data['slp']))
        st.session_state.patient_data['ca'] = st.selectbox("Number of Major Vessels (0-4)", [0, 1, 2, 3, 4], index=[0, 1, 2, 3, 4].index(st.session_state.patient_data['ca']))
        st.session_state.patient_data['thall'] = st.selectbox("Thal Rate (0-3)", [0, 1, 2, 3], index=[0, 1, 2, 3].index(st.session_state.patient_data['thall']))

    st.markdown("---")
    
    btn_col1, btn_col2 = st.columns([4, 1])
    
    with btn_col1:
        if st.button("Predict Risk", use_container_width=True):
            pd_data = st.session_state.patient_data
            features = np.array([[
                pd_data['age'], pd_data['sex'], pd_data['cp'], pd_data['trtbps'], 
                pd_data['chol'], pd_data['fbs'], pd_data['restecg'], pd_data['thalachh'], 
                pd_data['exng'], pd_data['oldpeak'], pd_data['slp'], pd_data['ca'], pd_data['thall']
            ]])
            
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)
            
            # حفظ النتيجة في الذاكرة
            st.session_state.prediction_result = prediction[0]

    with btn_col2:
        if st.button("🔄 Clear Data", use_container_width=True):
            # تصفير النتيجة والبيانات
            st.session_state.prediction_result = None
            st.session_state.patient_data = {
                'age': 50, 'sex': 1, 'cp': 0, 'trtbps': 120, 'chol': 200,
                'fbs': 0, 'restecg': 0, 'thalachh': 150, 'exng': 0,
                'oldpeak': 1.0, 'slp': 1, 'ca': 0, 'thall': 2
            }
            st.rerun()

    # عرض النتيجة المحفوظة بشكل مستمر
    if st.session_state.prediction_result is not None:
        if st.session_state.prediction_result == 1:
            st.error("🚨 **High Risk of Heart Attack!** Immediate medical consultation is advised.")
        else:
            st.success("✅ **Low Risk of Heart Attack.** Maintain a healthy lifestyle.")

# ==========================================
# الصفحة الثانية: معلومات النموذج
# ==========================================
elif page == "📊 Model Info":
    st.title("📊 Model Performance & Information")
    st.markdown("---")
    
    # 1. عرض مقاييس الأداء
    st.markdown("### 📈 Evaluation Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(label="Accuracy", value="83.6 %")
    col2.metric(label="Precision", value="84.3 %")
    col3.metric(label="Recall", value="87.8 %")
    col4.metric(label="F1-Score", value="86.0 %")
    
    st.markdown("---")

    # 2. عرض البيانات الحالية المدخلة في صفحة التوقع
    st.markdown("### 📋 Current Patient Data (From Prediction Page)")
    st.info("Below are the values currently stored in the system memory:")
    
    current_data = st.session_state.patient_data
    df_display = pd.DataFrame([current_data])
    st.table(df_display)

    st.markdown("---")

    # 3. شرح الخصائص الطبية (داخل قائمة منسدلة لتوفير المساحة)
    with st.expander("See Feature Descriptions "):
        st.write("- **Age**: Age of the patient")
        st.write("- **Sex**: 1 = Male, 0 = Female")
        st.write("- **cp**: Chest pain type (0-3)")
        st.write("- **trtbps**: Resting blood pressure (in mm Hg)")
        st.write("- **chol**: Cholestoral in mg/dl")
        st.write("- **fbs**: Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)")
        st.write("- **restecg**: Resting electrocardiographic results (0-2)")
        st.write("- **thalachh**: Maximum heart rate achieved")
        st.write("- **exng**: Exercise induced angina (1 = yes; 0 = no)")
        st.write("- **oldpeak**: ST depression induced by exercise relative to rest")
        st.write("- **slp**: The slope of the peak exercise ST segment (0-2)")
        st.write("- **ca**: Number of major vessels (0-4) colored by flourosopy")
        st.write("- **thall**: Thal rate (0-3)")

# ==========================================
# الصفحة الثالثة: عرض التقرير PDF
# ==========================================
elif page == "📄 Project Report":
    st.title("📄 Project Documentation")
    st.markdown("---")

    col_btn, _ = st.columns([2, 5])
    with col_btn:
        # زر التبديل بين اللغتين
        if st.session_state.pdf_lang == "EN":
            if st.button("🔄 Translate to Arabic (عرض النسخة العربية)"):
                st.session_state.pdf_lang = "AR"
                st.rerun()
        else:
            if st.button("🔄 Return to English (العودة للإنجليزية)"):
                st.session_state.pdf_lang = "EN"
                st.rerun()

    # تحديد مسار الملف بناءً على اللغة المختارة
    en_path = "Project heart taha mohamad EN.pdf"
    ar_path = "Project heart taha mohamad AR.pdf"
    current_pdf = en_path if st.session_state.pdf_lang == "EN" else ar_path
    
    st.markdown(f"**Showing:** {'English Version' if st.session_state.pdf_lang == 'EN' else 'النسخة العربية'}")
    
    # محاولة عرض الملف
    try:
        display_pdf(current_pdf)
    except Exception as e:
        st.error(f"Could not load PDF: {current_pdf}. Please make sure the file exists in your project folder with this exact name.")