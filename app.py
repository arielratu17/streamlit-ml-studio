import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from bson import ObjectId
from pymongo import MongoClient
from groq import Groq

from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    silhouette_score
)

st.set_page_config(page_title="Streamlit ML Studio", layout="wide")

# ==========================================
# KONEKSI MONGODB & GROQ
# ==========================================
@st.cache_resource
def init_mongo():
    client = MongoClient(st.secrets["MONGO_URI"])
    return client["streamlit_ml_studio"]

db = init_mongo()
col_datasets = db["datasets"]
col_experiments = db["experiments"]
col_chats = db["chat_history"]

groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# ==========================================
# FUNGSI BANTU DATABASE
# ==========================================
def load_builtin_dataset(name):
    if name == "Diabetes (Regresi)":
        data = load_diabetes(as_frame=True)
        return data.frame
    elif name == "Iris (Klasifikasi & Klasterisasi)":
        data = load_iris(as_frame=True)
        return data.frame
    elif name == "Wine (Klasifikasi & Klasterisasi)":
        data = load_wine(as_frame=True)
        return data.frame
    return pd.DataFrame()

def get_records_df(dataset_name):
    docs = list(col_datasets.find({"_dataset_name": dataset_name}))
    if not docs:
        return pd.DataFrame()
    df = pd.DataFrame(docs)
    df["_id"] = df["_id"].astype(str)
    return df

def save_experiment(module_name, dataset_name, model_name, params, metrics):
    col_experiments.insert_one({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "module": module_name,
        "dataset": dataset_name,
        "model": model_name,
        "params": params,
        "metrics": metrics
    })

# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
st.sidebar.title("🤖 Streamlit ML Studio")
st.sidebar.caption("scikit-learn + MongoDB Atlas + Groq")

menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "1. Manajemen Data (MongoDB CRUD)",
        "2. Regresi",
        "3. Klasifikasi",
        "4. Klasterisasi",
        "5. Riwayat Eksperimen & Diskusi AI (Groq)"
    ]
)

# ==========================================
# MENU 1: MANAJEMEN DATA (MONGODB CRUD)
# ==========================================
if menu == "1. Manajemen Data (MongoDB CRUD)":
    st.title("🗄️ Manajemen Dataset di MongoDB Atlas")
    st.info("Semua model di menu Regresi, Klasifikasi, dan Klasterisasi dilatih langsung dari data terbaru di MongoDB.")

    tab_import, tab_crud = st.tabs(["📤 Import Dataset ke MongoDB", "✏️ Kelola Data (CRUD)"])

    with tab_import:
        st.subheader("Unggah CSV atau Muat Dataset Bawaan")
        col1, col2 = st.columns(2)
        with col1:
            source_type = st.radio("Sumber Data:", ["Dataset Bawaan", "Unggah File CSV"])
        with col2:
            if source_type == "Dataset Bawaan":
                builtin_choice = st.selectbox("Pilih Dataset:", [
                    "Diabetes (Regresi)",
                    "Iris (Klasifikasi & Klasterisasi)",
                    "Wine (Klasifikasi & Klasterisasi)"
                ])
                target_ds_name = st.text_input("Nama Koleksi Dataset di MongoDB:", value=builtin_choice)
                if st.button("Simpan Dataset Bawaan ke MongoDB"):
                    df_new = load_builtin_dataset(builtin_choice)
                    col_datasets.delete_many({"_dataset_name": target_ds_name})
                    records = df_new.to_dict(orient="records")
                    for r in records:
                        r["_dataset_name"] = target_ds_name
                    col_datasets.insert_many(records)
                    st.success(f"Berhasil menyimpan {len(records)} baris ke dataset '{target_ds_name}'!")
            else:
                uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
                if uploaded is not None:
                    df_csv = pd.read_csv(uploaded)
                    st.dataframe(df_csv.head(), use_container_width=True)
                    target_ds_name = st.text_input("Nama Dataset di MongoDB:", value=uploaded.name.replace(".csv", ""))
                    if st.button("Simpan CSV ke MongoDB"):
                        col_datasets.delete_many({"_dataset_name": target_ds_name})
                        records = df_csv.to_dict(orient="records")
                        for r in records:
                            r["_dataset_name"] = target_ds_name
                        col_datasets.insert_many(records)
                        st.success(f"Berhasil menyimpan {len(records)} baris ke dataset '{target_ds_name}'!")

    with tab_crud:
        ds_names = col_datasets.distinct("_dataset_name")
        if not ds_names:
            st.warning("Belum ada dataset di MongoDB. Silakan import terlebih dahulu di tab sebelah.")
        else:
            selected_ds = st.selectbox("Pilih Dataset Aktif:", ds_names)
            df_curr = get_records_df(selected_ds)
            feature_cols = [c for c in df_curr.columns if c not in ["_id", "_dataset_name"]]

            st.subheader(f"📋 Tabel Data ({len(df_curr)} baris)")
            st.dataframe(df_curr[["_id"] + feature_cols], use_container_width=True)

            c_create, c_upd_del = st.columns(2)

            # CREATE
            with c_create:
                st.markdown("### ➕ Tambah Record Baru (Create)")
                with st.form("form_create"):
                    new_row = {}
                    for col in feature_cols:
                        if pd.api.types.is_numeric_dtype(df_curr[col]):
                            new_row[col] = st.number_input(f"{col}", value=float(df_curr[col].mean()))
                        else:
                            new_row[col] = st.text_input(f"{col}", value=str(df_curr[col].iloc[0]))
                    if st.form_submit_button("Tambah ke MongoDB"):
                        new_row["_dataset_name"] = selected_ds
                        col_datasets.insert_one(new_row)
                        st.success("Record berhasil ditambahkan!")
                        st.rerun()

            # UPDATE & DELETE
            with c_upd_del:
                st.markdown("### 🔄 Ubah / Hapus Record (Update & Delete)")
                selected_id = st.selectbox("Pilih `_id` Record:", df_curr["_id"].tolist())
                row_data = df_curr[df_curr["_id"] == selected_id].iloc[0]

                with st.form("form_update"):
                    upd_row = {}
                    for col in feature_cols:
                        if pd.api.types.is_numeric_dtype(df_curr[col]):
                            upd_row[col] = st.number_input(f"Edit {col}", value=float(row_data[col]), key=f"upd_{col}")
                        else:
                            upd_row[col] = st.text_input(f"Edit {col}", value=str(row_data[col]), key=f"upd_{col}")
                    col_b1, col_b2 = st.columns(2)
                    with col_b1:
                        btn_update = st.form_submit_button("Simpan Perubahan (Update)")
                    with col_b2:
                        btn_delete = st.form_submit_button("Hapus Record (Delete)")

                    if btn_update:
                        col_datasets.update_one({"_id": ObjectId(selected_id)}, {"$set": upd_row})
                        st.success("Record berhasil diperbarui!")
                        st.rerun()
                    if btn_delete:
                        col_datasets.delete_one({"_id": ObjectId(selected_id)})
                        st.warning("Record berhasil dihapus!")
                        st.rerun()

# ==========================================
# MENU 2: REGRESI
# ==========================================
elif menu == "2. Regresi":
    st.title("📈 Modul Regresi (scikit-learn)")
    ds_names = col_datasets.distinct("_dataset_name")
    if not ds_names:
        st.warning("Dataset kosong. Silakan isi data di menu Manajemen Data terlebih dahulu.")
    else:
        selected_ds = st.selectbox("Pilih Dataset dari MongoDB:", ds_names)
        df = get_records_df(selected_ds).drop(columns=["_id", "_dataset_name"])
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(num_cols) < 2:
            st.error("Dataset memerlukan minimal 2 kolom numerik.")
        else:
            target_col = st.selectbox("Pilih Kolom Target (Y):", num_cols, index=len(num_cols)-1)
            feat_cols = [c for c in num_cols if c != target_col]
            test_size = st.slider("Proporsi Data Uji (Test Size):", 0.1, 0.4, 0.2, 0.05)
            n_est = st.slider("Random Forest n_estimators:", 50, 300, 100, 50)

            X = df[feat_cols].dropna()
            y = df.loc[X.index, target_col]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest Regressor": RandomForestRegressor(n_estimators=n_est, random_state=42)
            }

            if st.button("Latih & Evaluasi Model Regresi"):
                st.session_state["reg_models"] = {}
                st.session_state["reg_feats"] = feat_cols
                eval_list = []

                fig, axes = plt.subplots(1, 2