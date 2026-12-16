from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASETS = {"Matematika": "mat", "Bahasa Portugis": "por"}
CLASSIFIERS = {
    "SVM": "svm",
    "Decision Tree": "tree",
    "Random Forest": "rf",
    "Gaussian Naive Bayes": "nb",
}

st.set_page_config(page_title="Prediksi Performa Siswa")
st.title("Prediksi Performa Siswa")
st.write(
    "Model dibuat dari dataset Student Performance. Prediksi kelulusan "
    "menggunakan nilai G3 >= 10 sebagai batas lulus."
)

dataset_name = st.selectbox("Mata pelajaran", list(DATASETS))
mode = st.radio("Jenis analisis", ["Prediksi kelulusan", "Clustering K-Means"])

if mode == "Prediksi kelulusan":
    algorithm = st.selectbox("Algoritma", list(CLASSIFIERS))
    artifact_name = f"{DATASETS[dataset_name]}_{CLASSIFIERS[algorithm]}.joblib"
else:
    artifact_name = f"{DATASETS[dataset_name]}_kmeans.joblib"

uploaded_file = st.file_uploader(
    "Unggah CSV siswa (gunakan pemisah titik koma ;)", type=["csv"]
)

if uploaded_file is not None:
    try:
        uploaded_data = pd.read_csv(uploaded_file, sep=";")
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"CSV tidak dapat dibaca: {error}")
        st.stop()

    artifact_path = ARTIFACT_DIR / artifact_name
    if not artifact_path.is_file():
        st.error(
            f"Model belum tersedia: {artifact_path}. Jalankan seluruh cell "
            "training dan penyimpanan model di svm.ipynb terlebih dahulu."
        )
        st.stop()

    bundle = joblib.load(artifact_path)
    feature_columns = bundle["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in uploaded_data]
    if missing_columns:
        st.error(f"Kolom berikut tidak ada di CSV: {', '.join(missing_columns)}")
        st.stop()

    features = uploaded_data.loc[:, feature_columns]
    predictions = bundle["pipeline"].predict(features)
    results = uploaded_data.copy()

    if mode == "Prediksi kelulusan":
        results["Prediksi"] = [
            "Lulus" if prediction == 1 else "Tidak lulus"
            for prediction in predictions
        ]
    else:
        results["Cluster"] = predictions

    st.success(f"Prediksi selesai untuk {len(results)} baris.")
    st.dataframe(results.head(20), use_container_width=True)
    st.download_button(
        "Unduh hasil sebagai CSV",
        data=results.to_csv(index=False, sep=";").encode("utf-8"),
        file_name="hasil_prediksi_siswa.csv",
        mime="text/csv",
    )
else:
    st.info("Pilih mata pelajaran dan algoritma, lalu unggah file CSV.")
