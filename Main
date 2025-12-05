import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

# --- إعداد الصفحة ---
st.set_page_config(page_title="توقعات الطول", layout="centered", page_icon="🧠")

# --- تهيئة الذاكرة (Session State) ---
if 'data_storage' not in st.session_state:
    st.session_state['data_storage'] = pd.DataFrame(columns=['العمر', 'الطبقة', 'الاصول', 'الصحة', 'الطول'])
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'encoders' not in st.session_state:
    st.session_state['encoders'] = {
        'class': LabelEncoder(),
        'origin': LabelEncoder(),
        'health': LabelEncoder()
    }

# --- وظائف مساعدة ---
def train_model():
    try:
        df = st.session_state['data_storage'].copy()
        if df.empty:
            return False, "لا توجد بيانات للتدريب"
        
        # تحويل البيانات الرقمية
        df['العمر'] = pd.to_numeric(df['العمر'])
        df['الطول'] = pd.to_numeric(df['الطول'])
        
        # التشفير (Encoding)
        df['الطبقة_كود'] = st.session_state['encoders']['class'].fit_transform(df['الطبقة'])
        df['الاصول_كود'] = st.session_state['encoders']['origin'].fit_transform(df['الاصول'])
        df['الصحة_كود'] = st.session_state['encoders']['health'].fit_transform(df['الصحة'])
        
        X = df[['العمر', 'الطبقة_كود', 'الاصول_كود', 'الصحة_كود']]
        y = df['الطول']
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        st.session_state['model'] = model
        return True, f"✅ تم التدريب على {len(df)} حالة!"
    except Exception as e:
        return False, f"خطأ: {e}"

# --- الواجهة الرئيسية ---
st.title("🧠 برنامج توقع الطول الذكي")

# القائمة الجانبية للتنقل
menu = st.sidebar.selectbox("القائمة", ["الرئيسية", "إدخال بيانات وتدريب", "توقع الطول"])

if menu == "الرئيسية":
    st.write("### مرحباً بك في نظام الذكاء الاصطناعي")
    st.info("هذا النظام يتعلم من البيانات التي تدخلها لتوقع الطول بناءً على المواصفات.")
    st.metric(label="عدد الحالات المسجلة", value=len(st.session_state['data_storage']))
    if st.button("♻️ إعادة ضبط النظام (مسح الذاكرة)"):
        st.session_state['data_storage'] = pd.DataFrame(columns=['العمر', 'الطبقة', 'الاصول', 'الصحة', 'الطول'])
        st.session_state['model'] = None
        st.rerun()

elif menu == "إدخال بيانات وتدريب":
    st.header("📂 تغذية النظام بالبيانات")
    
    with st.expander("إضافة بيانات يدوياً (حالة واحدة)"):
        c1, c2 = st.columns(2)
        age = c1.number_input("العمر", min_value=1, step=1)
        height = c2.number_input("الطول (سم)", min_value=50.0, step=0.1)
        s_class = st.selectbox("الطبقة", ["فقيرة", "متوسطة", "غنية"])
        s_origin = st.text_input("الأصول (مثال: عربي)")
        s_health = st.selectbox("الصحة", ["سليم", "مريض", "رياضي"])
        
        if st.button("إضافة للحافظة"):
            if s_origin:
                new_row = {'العمر': age, 'الطبقة': s_class, 'الاصول': s_origin, 'الصحة': s_health, 'الطول': height}
                st.session_state['data_storage'] = pd.concat([st.session_state['data_storage'], pd.DataFrame([new_row])], ignore_index=True)
                st.success("تمت الإضافة!")
            else:
                st.error("يرجى كتابة الأصول")

    st.write("---")
    st.subheader("البيانات الحالية:")
    st.dataframe(st.session_state['data_storage'])
    
    if st.button("🚀 تدريب النموذج الآن"):
        success, msg = train_model()
        if success:
            st.success(msg)
        else:
            st.error(msg)

elif menu == "توقع الطول":
    st.header("🔍 التنبؤ")
    
    if st.session_state['model'] is None:
        st.warning("⚠️ يجب تدريب النموذج أولاً من قائمة التدريب!")
    else:
        # استخراج الخيارات المتاحة من البيانات المدربة
        opts_class = list(st.session_state['data_storage']['الطبقة'].unique())
        opts_origin = list(st.session_state['data_storage']['الاصول'].unique())
        opts_health = list(st.session_state['data_storage']['الصحة'].unique())
        
        p_age = st.number_input("العمر", min_value=1, value=25)
        p_class = st.selectbox("الطبقة", opts_class)
        p_origin = st.selectbox("الأصول", opts_origin)
        p_health = st.selectbox("الصحة", opts_health)
        
        if st.button("أحسب الطول المتوقع"):
            try:
                # تحويل المدخلات لأرقام
                v_class = st.session_state['encoders']['class'].transform([p_class])[0]
                v_origin = st.session_state['encoders']['origin'].transform([p_origin])[0]
                v_health = st.session_state['encoders']['health'].transform([p_health])[0]
                
                prediction = st.session_state['model'].predict([[p_age, v_class, v_origin, v_health]])[0]
                
                st.success(f"الطول المتوقع هو: **{prediction:.1f} سم**")
                
                # حساب النطاق (Uncertainty)
                estimators = st.session_state['model'].estimators_
                preds = [est.predict([[p_age, v_class, v_origin, v_health]])[0] for est in estimators]
                low, high = np.percentile(preds, [10, 90])
                st.caption(f"نطاق الثقة (10%-90%): بين {low:.1f} و {high:.1f} سم")
                
            except Exception as e:
                st.error(f"حدث خطأ (ربما اخترت قيمة غير موجودة في التدريب): {e}")

