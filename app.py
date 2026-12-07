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

                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                for idx, (m_name, model) in enumerate(models.items()):
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    mae = round(mean_absolute_error(y_test, preds), 4)
                    rmse = round(root_mean_squared_error(y_test, preds), 4)
                    r2 = round(r2_score(y_test, preds), 4)

                    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2}
                    eval_list.append({"Model": m_name, **metrics})
                    st.session_state["reg_models"][m_name] = model
                    save_experiment("Regresi", selected_ds, m_name, {"test_size": test_size, "n_estimators": n_est}, metrics)

                    axes[idx].scatter(y_test, preds, alpha=0.7, edgecolors="k")
                    axes[idx].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
                    axes[idx].set_title(f"{m_name} (R² = {r2})")
                    axes[idx].set_xlabel("Nilai Aktual")
                    axes[idx].set_ylabel("Nilai Prediksi")

                st.subheader("📊 Perbandingan Metrik Regresi")
                st.dataframe(pd.DataFrame(eval_list), use_container_width=True)
                st.pyplot(fig)
                st.success("Hasil eksperimen berhasil disimpan ke MongoDB!")

            if "reg_models" in st.session_state and st.session_state.get("reg_feats") == feat_cols:
                st.subheader("🔮 Prediksi Data Baru")
                with st.form("form_pred_reg"):
                    input_vals = {}
                    cols_ui = st.columns(3)
                    for i, c in enumerate(feat_cols):
                        with cols_ui[i % 3]:
                            input_vals[c] = st.number_input(f"{c}", value=float(X[c].mean()), key=f"reg_in_{c}")
                    if st.form_submit_button("Prediksi Sekarang"):
                        in_df = pd.DataFrame([input_vals])
                        for m_name, m_obj in st.session_state["reg_models"].items():
                            pred_val = m_obj.predict(in_df)[0]
                            st.write(f"**{m_name}:** `{pred_val:.4f}`")

# ==========================================
# MENU 3: KLASIFIKASI
# ==========================================
elif menu == "3. Klasifikasi":
    st.title("🎯 Modul Klasifikasi (scikit-learn)")
    ds_names = col_datasets.distinct("_dataset_name")
    if not ds_names:
        st.warning("Dataset kosong. Silakan isi data di menu Manajemen Data terlebih dahulu.")
    else:
        selected_ds = st.selectbox("Pilih Dataset dari MongoDB:", ds_names)
        df = get_records_df(selected_ds).drop(columns=["_id", "_dataset_name"])
        all_cols = df.columns.tolist()

        default_idx = all_cols.index("target") if "target" in all_cols else len(all_cols) - 1
        target_col = st.selectbox("Pilih Kolom Target Kelas (Y):", all_cols, index=default_idx)
        feat_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        test_size = st.slider("Proporsi Data Uji (Stratified):", 0.1, 0.4, 0.2, 0.05)
        max_depth = st.slider("Decision Tree max_depth:", 2, 20, 5)

        if st.button("Latih & Evaluasi Model Klasifikasi"):
            X = df[feat_cols].dropna()
            y = df.loc[X.index, target_col]

            if y.nunique() < 2 or y.nunique() > 20:
                st.error("Kolom target harus berupa kelas kategori (2–20 kelas unik), seperti kolom 'target' pada dataset Wine atau Iris.")
                st.stop()

            stratify_param = y if y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify_param
            )
            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train)
            X_test_sc = scaler.transform(X_test)

            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
                "Decision Tree": DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            }

            eval_list = []
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            labels = sorted(y.unique())

            for idx, (m_name, model) in enumerate(models.items()):
                model.fit(X_train_sc, y_train)
                preds = model.predict(X_test_sc)
                metrics = {
                    "Accuracy": round(accuracy_score(y_test, preds), 4),
                    "Precision": round(precision_score(y_test, preds, average="weighted", zero_division=0), 4),
                    "Recall": round(recall_score(y_test, preds, average="weighted", zero_division=0), 4),
                    "F1-Score": round(f1_score(y_test, preds, average="weighted", zero_division=0), 4)
                }
                eval_list.append({"Model": m_name, **metrics})
                save_experiment("Klasifikasi", selected_ds, m_name, {"test_size": test_size, "max_depth": max_depth}, metrics)

                cm = confusion_matrix(y_test, preds, labels=labels)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[idx])
                axes[idx].set_title(f"Confusion Matrix: {m_name}")
                axes[idx].set_xlabel("Prediksi")
                axes[idx].set_ylabel("Aktual")

            st.subheader("📊 Perbandingan Metrik Klasifikasi")
            st.dataframe(pd.DataFrame(eval_list), use_container_width=True)
            st.pyplot(fig)
            st.success("Hasil eksperimen klasifikasi disimpan ke MongoDB!")
# ==========================================
# MENU 4: KLASTERISASI
# ==========================================
elif menu == "4. Klasterisasi":
    st.title("🧩 Modul Klasterisasi (scikit-learn)")
    ds_names = col_datasets.distinct("_dataset_name")
    if not ds_names:
        st.warning("Dataset kosong. Silakan isi data di menu Manajemen Data terlebih dahulu.")
    else:
        selected_ds = st.selectbox("Pilih Dataset dari MongoDB:", ds_names)
        df = get_records_df(selected_ds).drop(columns=["_id", "_dataset_name"])
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        selected_feats = st.multiselect("Pilih Fitur untuk Klasterisasi:", num_cols, default=num_cols[:min(4, len(num_cols))])
        k_clusters = st.slider("Jumlah Klaster (K):", 2, 8, 3)
        second_method = st.selectbox("Metode Pembanding Kedua:", ["Agglomerative Clustering", "DBSCAN"])
        eps_val = st.slider("DBSCAN eps (jika memilih DBSCAN):", 0.2, 3.0, 0.8, 0.1)

        if len(selected_feats) >= 2 and st.button("Jalankan Analisis Klasterisasi"):
            X = df[selected_feats].dropna()
            X_sc = StandardScaler().fit_transform(X)

            inertias, sil_scores = [], []
            k_range = range(2, 9)
            for k in k_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_sc)
                inertias.append(km.inertia_)
                sil_scores.append(silhouette_score(X_sc, km.labels_))

            fig_eval, ax_e = plt.subplots(1, 2, figsize=(12, 4))
            ax_e[0].plot(list(k_range), inertias, "bo-")
            ax_e[0].set_title("Metode Elbow (Inertia)")
            ax_e[0].set_xlabel("Jumlah Klaster (K)")
            ax_e[0].set_ylabel("Inertia")

            ax_e[1].plot(list(k_range), sil_scores, "go-")
            ax_e[1].set_title("Silhouette Score vs K")
            ax_e[1].set_xlabel("Jumlah Klaster (K)")
            ax_e[1].set_ylabel("Silhouette Score")
            st.pyplot(fig_eval)

            km_model = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
            labels_km = km_model.fit_predict(X_sc)
            sil_km = round(silhouette_score(X_sc, labels_km), 4)
            save_experiment("Klasterisasi", selected_ds, "KMeans", {"n_clusters": k_clusters}, {"Silhouette": sil_km})

            if second_method == "Agglomerative Clustering":
                m2 = AgglomerativeClustering(n_clusters=k_clusters)
                labels_m2 = m2.fit_predict(X_sc)
            else:
                m2 = DBSCAN(eps=eps_val, min_samples=5)
                labels_m2 = m2.fit_predict(X_sc)

            unique_m2 = set(labels_m2)
            if len(unique_m2) > 1 and not (len(unique_m2) == 2 and -1 in unique_m2 and list(labels_m2).count(-1) == len(labels_m2)-1):
                sil_m2 = round(silhouette_score(X_sc, labels_m2), 4)
            else:
                sil_m2 = -1.0
            save_experiment("Klasterisasi", selected_ds, second_method, {"k_or_eps": k_clusters if second_method == "Agglomerative Clustering" else eps_val}, {"Silhouette": sil_m2})

            st.write(f"**Silhouette Score KMeans:** `{sil_km}` | **{second_method}:** `{sil_m2}`")

            pca = PCA(n_components=2, random_state=42)
            X_pca = pca.fit_transform(X_sc)

            fig_pca, ax_p = plt.subplots(1, 2, figsize=(12, 4.5))
            sc1 = ax_p[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_km, cmap="viridis", alpha=0.8)
            ax_p[0].set_title(f"PCA 2D - KMeans (K={k_clusters})")
            plt.colorbar(sc1, ax=ax_p[0])

            sc2 = ax_p[1].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_m2, cmap="plasma", alpha=0.8)
            ax_p[1].set_title(f"PCA 2D - {second_method}")
            plt.colorbar(sc2, ax=ax_p[1])
            st.pyplot(fig_pca)

            st.subheader("📋 Profil Rata-Rata Tiap Klaster (KMeans)")
            df_prof = X.copy()
            df_prof["Cluster"] = labels_km
            st.dataframe(df_prof.groupby("Cluster").mean().round(4), use_container_width=True)

# ==========================================
# MENU 5: RIWAYAT EKSPERIMEN & DISKUSI GROQ
# ==========================================
elif menu == "5. Riwayat Eksperimen & Diskusi AI (Groq)":
    st.title("💬 Riwayat Eksperimen & Diskusi dengan Groq AI")

    def ask_groq(messages):
        candidate_models = [
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "meta-llama/llama-4-scout-17b-16e-instruct"
        ]
        last_err = None
        for m_name in candidate_models:
            try:
                res = groq_client.chat.completions.create(
                    model=m_name,
                    messages=messages
                )
                return res.choices[0].message.content
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"Semua model Groq gagal dihubungi: {last_err}")

    exps = list(col_experiments.find().sort("_id", -1).limit(20))
    if not exps:
        st.warning("Belum ada riwayat eksperimen. Jalankan model di menu Regresi, Klasifikasi, atau Klasterisasi terlebih dahulu.")
    else:
        df_exp = pd.DataFrame(exps).drop(columns=["_id"])
        st.subheader("📜 Riwayat Eksperimen Tersimpan di MongoDB")
        st.dataframe(df_exp, use_container_width=True)

        if "messages" not in st.session_state:
            saved_chats = list(col_chats.find().sort("_id", 1))
            st.session_state["messages"] = [{"role": c["role"], "content": c["content"]} for c in saved_chats]

        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            analyze_btn = st.button("🤖 Diskusikan dengan AI (Analisis Metrik Terbaru)")
        with col_btn2:
            if st.button("🗑️ Bersihkan Riwayat Chat"):
                col_chats.delete_many({})
                st.session_state["messages"] = []
                st.rerun()

        ringkasan_exp = df_exp.head(10).to_string(index=False)

        if analyze_btn:
            prompt_awal = (
                "Berikut adalah hasil eksperimen Machine Learning terbaru saya dari MongoDB:\n\n"
                f"{ringkasan_exp}\n\n"
                "Tolong jelaskan arti metrik-metrik tersebut dalam bahasa Indonesia yang mudah dipahami, "
                "bandingkan performa antar model yang diuji, dan berikan saran perbaikan konkret."
            )
            st.session_state["messages"].append({"role": "user", "content": prompt_awal})
            col_chats.insert_one({"role": "user", "content": prompt_awal, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})

            ai_reply = ask_groq([
                {"role": "system", "content": "Anda adalah asisten dosen Data Science dan Machine Learning yang menjawab dalam bahasa Indonesia secara terstruktur dan analitis."},
                *st.session_state["messages"]
            ])
            st.session_state["messages"].append({"role": "assistant", "content": ai_reply})
            col_chats.insert_one({"role": "assistant", "content": ai_reply, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_input := st.chat_input("Tanyakan lanjutan seputar hasil model Anda..."):
            st.session_state["messages"].append({"role": "user", "content": user_input})
            col_chats.insert_one({"role": "user", "content": user_input, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                ai_reply = ask_groq([
                    {"role": "system", "content": f"Anda adalah asisten Data Science berbahasa Indonesia. Konteks eksperimen user:\n{ringkasan_exp}"},
                    *st.session_state["messages"]
                ])
                st.markdown(ai_reply)
                st.session_state["messages"].append({"role": "assistant", "content": ai_reply})
                col_chats.insert_one({"role": "assistant", "content": ai_reply, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
