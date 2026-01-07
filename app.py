import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Network IDS Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Tombol Reset Cache di Sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    if st.button("Hapus Cache & Reset"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

st.title("🛡️ Network Intrusion Detection System (IDS)")

# ==========================================
# 1. FUNGSI LOAD DATA (DENGAN PERBAIKAN KOLOM)
# ==========================================
@st.cache_data
def load_data():
    # KITA TAMBAHKAN 'difficulty' (KOLOM KE-43) AGAR DATA TIDAK BERGESER
    col_names = ["duration","protocol_type","service","flag","src_bytes",
        "dst_bytes","land","wrong_fragment","urgent","hot","num_failed_logins",
        "logged_in","num_compromised","root_shell","su_attempted","num_root",
        "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate",
        "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
        "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
        "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
        "dst_host_rerror_rate","dst_host_srv_rerror_rate","label", "difficulty"] # <--- INI KUNCINYA

    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
    
    # Download data
    df = pd.read_csv(url, header=None, names=col_names)
    
    # Hapus kolom difficulty karena tidak dipakai
    if 'difficulty' in df.columns:
        df.drop('difficulty', axis=1, inplace=True)
    
    # Buat target encoded (0 dan 1)
    # Pastikan label dibersihkan dari spasi dan huruf kecil
    df['target_encoded'] = df['label'].astype(str).str.lower().str.strip().apply(lambda x: 0 if x == 'normal' else 1)
    
    return df

@st.cache_resource
def train_models(df):
    df_processed = df.copy()
    
    # A. Persiapan Encoder (EXPLICIT)
    # Kita tentukan manual kolom mana yang teks agar tidak salah deteksi
    cols_to_encode = ['protocol_type', 'service', 'flag']
    encoders = {}
    
    for col in cols_to_encode:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            encoders[col] = le
    
    # B. Split X dan y
    X = df_processed.drop(['label', 'target_encoded'], axis=1, errors='ignore')
    y = df_processed['target_encoded']
    
    # Pastikan X hanya angka (double protection)
    X = X.select_dtypes(include=[np.number])

    # C. Scaling
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # D. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # E. Training Model
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    
    dt = DecisionTreeClassifier(criterion='gini', random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    
    results = {
        'nb_model': nb,
        'dt_model': dt,
        'scaler': scaler,
        'encoders': encoders,
        'y_test': y_test,
        'y_pred_nb': y_pred_nb,
        'y_pred_dt': y_pred_dt,
        'X_columns': X.columns
    }
    return results

# ==========================================
# EKSEKUSI PROGRAM UTAMA
# ==========================================
try:
    with st.spinner('⏳ Sedang memproses data (Mungkin butuh 30 detik)...'):
        df = load_data()
        results = train_models(df)
    
    # ==========================================
    # TAMPILAN DASHBOARD (TABS)
    # ==========================================
    tab1, tab2, tab3 = st.tabs(["📊 Laporan Evaluasi", "🔍 Simulasi Deteksi", "📂 Data Mentah"])

    with tab1:
        st.header("Hasil Evaluasi Model")
        
        # Metrics Score
        col1, col2 = st.columns(2)
        acc_nb = accuracy_score(results['y_test'], results['y_pred_nb'])
        acc_dt = accuracy_score(results['y_test'], results['y_pred_dt'])
        
        with col1:
            st.info(f"**Akurasi Naive Bayes:** {acc_nb*100:.2f}%")
        with col2:
            st.success(f"**Akurasi Decision Tree:** {acc_dt*100:.2f}%")
            
        st.divider()
        
        # Visualisasi
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.subheader("Distribusi Data")
            # Gunakan Streamlit Native Chart (Lebih Stabil daripada Matplotlib)
            chart_data = df['target_encoded'].value_counts()
            chart_data.index = ['Normal' if i==0 else 'Serangan' for i in chart_data.index]
            st.bar_chart(chart_data)
            
        with col_g2:
            st.subheader("Confusion Matrix")
            model_option = st.radio("Pilih Model:", ["Naive Bayes", "Decision Tree"], horizontal=True)
            
            fig, ax = plt.subplots(figsize=(6, 4))
            
            if model_option == "Naive Bayes":
                cm = confusion_matrix(results['y_test'], results['y_pred_nb'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
            else:
                cm = confusion_matrix(results['y_test'], results['y_pred_dt'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False, ax=ax)
                
            ax.set_ylabel('Aktual')
            ax.set_xlabel('Prediksi')
            st.pyplot(fig)

    with tab2:
        st.header("Simulasi Deteksi Intrusi")
        
        # Cek apakah encoder berhasil dimuat
        enc_proto = results['encoders'].get('protocol_type')
        enc_service = results['encoders'].get('service')
        enc_flag = results['encoders'].get('flag')
        
        if enc_proto and enc_service and enc_flag:
            col_in1, col_in2 = st.columns(2)
            with col_in1:
                input_duration = st.number_input("Duration", min_value=0, value=0)
                input_protocol = st.selectbox("Protocol", enc_proto.classes_)
                input_service = st.selectbox("Service", enc_service.classes_)
                
            with col_in2:
                input_src_bytes = st.number_input("Source Bytes", min_value=0, value=100)
                input_dst_bytes = st.number_input("Dst Bytes", min_value=0, value=0)
                input_flag = st.selectbox("Flag", enc_flag.classes_)

            if st.button("🔎 Deteksi Sekarang", type="primary"):
                # Siapkan fitur default (0 semua)
                features = np.zeros((1, len(results['X_columns'])))
                
                # Transform input user
                try:
                    prot_enc = enc_proto.transform([input_protocol])[0]
                    serv_enc = enc_service.transform([input_service])[0]
                    flag_enc = enc_flag.transform([input_flag])[0]
                    
                    # Mapping manual (Asumsi urutan kolom di X)
                    # Kita cari index kolom biar tepat
                    cols = list(results['X_columns'])
                    features[0, cols.index('duration')] = input_duration
                    features[0, cols.index('protocol_type')] = prot_enc
                    features[0, cols.index('service')] = serv_enc
                    features[0, cols.index('flag')] = flag_enc
                    features[0, cols.index('src_bytes')] = input_src_bytes
                    features[0, cols.index('dst_bytes')] = input_dst_bytes
                    
                    # Scaling
                    features_scaled = results['scaler'].transform(features)
                    
                    # Prediksi
                    pred_nb = results['nb_model'].predict(features_scaled)[0]
                    pred_dt = results['dt_model'].predict(features_scaled)[0]
                    
                    st.divider()
                    c_res1, c_res2 = st.columns(2)
                    
                    with c_res1:
                        if pred_nb == 0:
                            st.info("🔵 Naive Bayes: **NORMAL**")
                        else:
                            st.error("🔴 Naive Bayes: **SERANGAN**")
                            
                    with c_res2:
                        if pred_dt == 0:
                            st.success("🟢 Decision Tree: **NORMAL**")
                        else:
                            st.error("🔴 Decision Tree: **SERANGAN**")
                            
                except Exception as e:
                    st.error(f"Error prediksi: {e}")
        else:
            st.error("Gagal memuat Encoder. Data mungkin korup. Silakan Reset Cache.")

    with tab3:
        st.header("Dataset NSL-KDD")
        st.write(f"Total Data: {df.shape[0]} Baris")
        st.dataframe(df.head(100))

except Exception as e:
    st.error(f"Terjadi kesalahan fatal: {e}")
    st.warning("Silakan klik tombol 'Hapus Cache & Reset' di Sidebar kiri.")