from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
DATASETS = {
    "Matematika": ("mat", "student-mat.csv"),
    "Bahasa Portugis": ("por", "student-por.csv"),
}
CLASSIFIERS = {
    "SVM": "svm",
    "Decision Tree": "tree",
    "Random Forest": "rf",
    "Gaussian Naive Bayes": "nb",
}
PAGES = [
    "Beranda",
    "Tentang Dataset",
    "Eksplorasi Data (EDA)",
    "Preprocessing",
    "Modelling & Evaluasi",
    "Prediksi Siswa",
    "Clustering K-Means",
    "Kesimpulan",
]
TEAM = [
    ("Miftah Faridh Akhzanesa", "241011402967"),
    ("Fazel Aditya Ramadhan", "241011400364"),
    ("Rama Abiyasa", "241011400301"),
]


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


@st.cache_resource
def load_model(path: Path) -> dict:
    return joblib.load(path)


@st.cache_data
def evaluate_models(data: pd.DataFrame, dataset_slug: str) -> pd.DataFrame:
    features = data.drop(columns=["G3"])
    target = data["G3"].ge(10).astype("int8")
    _, X_test, _, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    rows = []

    for model_name, model_slug in CLASSIFIERS.items():
        bundle = load_model(ARTIFACT_DIR / f"{dataset_slug}_{model_slug}.joblib")
        predictions = bundle["pipeline"].predict(X_test)
        rows.append(
            {
                "Algoritma": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
                "F1 macro": f1_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("F1 macro", ascending=False)


st.set_page_config(
    page_title="Student Performance Lab",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f7f9ff 0%, #ffffff 360px);
    }
    [data-testid="stSidebar"] {
        background: #101a35;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stSidebar"] label {
        color: #f4f6ff !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #b7c1d8 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #17213a !important;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6eaf2;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 3px 14px rgba(21, 37, 75, 0.06);
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Student Lab")
    st.caption("Machine Learning · Student Performance")
    page = st.selectbox("Navigasi", PAGES, key="page_nav")
    dataset_name = st.selectbox(
        "Mata pelajaran", list(DATASETS), key="dataset_select"
    )
    st.divider()
    st.caption("Proyek Machine Learning")
    st.caption("Dataset tersedia langsung di aplikasi.")

dataset_slug, dataset_filename = DATASETS[dataset_name]
dataset_path = DATA_DIR / dataset_filename
if not dataset_path.is_file():
    st.error(f"Dataset aplikasi tidak ditemukan: {dataset_path}")
    st.stop()

data = load_dataset(dataset_path)
target = data["G3"].ge(10)

if page == "Beranda":
    st.title("Prediksi Performa Siswa")
    st.write(
        "Eksplorasi dataset performa siswa dan bandingkan beberapa algoritma "
        "machine learning untuk memperkirakan kelulusan."
    )
    st.caption(
        f"Mata pelajaran: {dataset_name} · Kelulusan didefinisikan sebagai nilai G3 ≥ 10."
    )

    best_model = evaluate_models(data, dataset_slug).iloc[0]
    metrics = st.columns(4)
    metrics[0].metric("Jumlah siswa", f"{len(data):,}")
    metrics[1].metric("Jumlah fitur", len(data.columns) - 1)
    metrics[2].metric("Tingkat kelulusan", f"{target.mean():.1%}")
    metrics[3].metric(
        "Model terbaik (F1)",
        best_model["Algoritma"],
        f"F1 {best_model['F1 macro']:.3f}",
    )

    st.divider()
    st.subheader("Alur proyek")
    workflow = st.columns(4)
    workflow[0].info("**1. Dataset**\n\nKenali 33 atribut siswa.")
    workflow[1].info("**2. Eksplorasi**\n\nLihat nilai, kelulusan, dan kehadiran.")
    workflow[2].info("**3. Pemodelan**\n\nBandingkan empat algoritma klasifikasi.")
    workflow[3].info("**4. Prediksi**\n\nCoba prediksi siswa dan clustering.")

    st.subheader("Cuplikan data")
    st.dataframe(data.head(8), width="stretch", hide_index=True)

    st.subheader("Anggota tim")
    member_columns = st.columns(len(TEAM))
    for column, (name, student_id) in zip(member_columns, TEAM):
        with column:
            st.markdown(f"**{name}**")
            st.caption(f"NIM {student_id}")

elif page == "Tentang Dataset":
    st.title("Tentang Dataset")
    st.write(
        "Dataset Student Performance berisi atribut demografi, keluarga, "
        "kebiasaan belajar, kehadiran, dan nilai siswa."
    )
    metrics = st.columns(3)
    metrics[0].metric("Jumlah baris", f"{len(data):,}")
    metrics[1].metric("Jumlah kolom", len(data.columns))
    metrics[2].metric("Nilai G3 rata-rata", f"{data['G3'].mean():.2f} / 20")
    st.subheader("Pratinjau data")
    st.dataframe(data, width="stretch", height=470, hide_index=True)
    st.download_button(
        "Unduh dataset",
        data=data.to_csv(index=False, sep=";").encode("utf-8"),
        file_name=dataset_filename,
        mime="text/csv",
    )
    st.subheader("Jenis kolom")
    schema = pd.DataFrame(
        {
            "Kolom": data.columns,
            "Tipe data": data.dtypes.astype(str).values,
            "Nilai unik": data.nunique().values,
        }
    )
    st.dataframe(schema, width="stretch", hide_index=True)

elif page == "Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data")
    left, right = st.columns(2)
    with left:
        st.subheader("Distribusi nilai akhir (G3)")
        grade_counts = data["G3"].value_counts().sort_index()
        st.bar_chart(grade_counts, x_label="Nilai G3", y_label="Jumlah siswa")
    with right:
        st.subheader("Status kelulusan")
        pass_counts = target.map({True: "Lulus", False: "Tidak lulus"}).value_counts()
        st.bar_chart(pass_counts, x_label="Status", y_label="Jumlah siswa")

    st.subheader("Rata-rata nilai per periode")
    grade_summary = data.groupby(target.map({True: "Lulus", False: "Tidak lulus"}))[
        ["G1", "G2", "G3"]
    ].mean()
    grade_summary.index.name = "Status"
    st.bar_chart(grade_summary, y_label="Nilai rata-rata")

    left, right = st.columns(2)
    with left:
        st.subheader("Kehadiran")
        st.bar_chart(
            data["absences"].value_counts().sort_index(),
            x_label="Jumlah ketidakhadiran",
            y_label="Jumlah siswa",
        )
    with right:
        st.subheader("Korelasi nilai")
        st.dataframe(
            data[["G1", "G2", "G3", "studytime", "failures", "absences"]]
            .corr()
            .round(2),
            width="stretch",
        )

elif page == "Preprocessing":
    st.title("Preprocessing")
    st.write(
        "Teks kategori diubah dengan One-Hot Encoding dan fitur numerik "
        "dinormalisasi. Seluruh preprocessing dipasang di dalam pipeline model."
    )
    missing = data.isna().sum().rename("Nilai kosong").to_frame()
    metrics = st.columns(3)
    metrics[0].metric("Nilai kosong", int(data.isna().sum().sum()))
    metrics[1].metric("Kolom kategori", len(data.select_dtypes(exclude="number").columns))
    metrics[2].metric("Kolom numerik", len(data.select_dtypes(include="number").columns))

    st.subheader("Pemeriksaan nilai kosong")
    st.dataframe(missing, width="stretch")
    st.subheader("Target klasifikasi")
    target_counts = target.map({True: "Lulus", False: "Tidak lulus"}).value_counts()
    st.bar_chart(target_counts, x_label="Status", y_label="Jumlah siswa")
    st.info(
        "Target dibuat dari G3 (lulus jika G3 ≥ 10). G3 sengaja dikeluarkan "
        "dari fitur input untuk mencegah kebocoran target."
    )

elif page == "Modelling & Evaluasi":
    st.title("Modelling & Evaluasi")
    st.write(
        "Empat model klasifikasi dievaluasi pada data uji 20% dengan pembagian "
        "stratified dan random_state 42."
    )
    results = evaluate_models(data, dataset_slug)
    best_model = results.iloc[0]
    metrics = st.columns(3)
    metrics[0].metric("Model terbaik (F1 macro)", best_model["Algoritma"])
    metrics[1].metric("F1 macro", f"{best_model['F1 macro']:.3f}")
    metrics[2].metric("Accuracy", f"{best_model['Accuracy']:.1%}")
    st.subheader("Perbandingan model pada data uji")
    st.bar_chart(results.set_index("Algoritma")[["Accuracy", "Balanced accuracy", "F1 macro"]])
    st.dataframe(
        results.style.format(
            {
                "Accuracy": "{:.3f}",
                "Balanced accuracy": "{:.3f}",
                "F1 macro": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Model dan preprocessing disimpan sebagai pipeline agar langkah "
        "transformasi saat prediksi konsisten dengan training."
    )

elif page == "Prediksi Siswa":
    st.title("Prediksi Satu Siswa")
    st.write("Pilih siswa dari dataset bawaan, lalu bandingkan prediksi dengan nilai aktual.")
    algorithm = st.selectbox(
        "Algoritma klasifikasi", list(CLASSIFIERS), key="prediction_algorithm"
    )
    student_number = st.number_input(
        "Nomor baris siswa",
        min_value=1,
        max_value=len(data),
        value=1,
        step=1,
    )
    row_index = int(student_number) - 1
    st.dataframe(data.iloc[[row_index]], width="stretch", hide_index=True)
    model_path = ARTIFACT_DIR / f"{dataset_slug}_{CLASSIFIERS[algorithm]}.joblib"
    if not model_path.is_file():
        st.error(f"File model tidak ditemukan: {model_path}")
        st.stop()
    bundle = load_model(model_path)

    if st.button("Jalankan prediksi", type="primary"):
        features = data.loc[[row_index], bundle["feature_columns"]]
        prediction = int(bundle["pipeline"].predict(features)[0])
        predicted_label = "Lulus" if prediction == 1 else "Tidak lulus"
        actual_label = "Lulus" if data.loc[row_index, "G3"] >= 10 else "Tidak lulus"
        result_columns = st.columns(3)
        result_columns[0].metric("Prediksi model", predicted_label)
        result_columns[1].metric("Status sebenarnya", actual_label)
        result_columns[2].metric("Nilai akhir G3", int(data.loc[row_index, "G3"]))
        if predicted_label == actual_label:
            st.success("Prediksi model sesuai dengan status aktual siswa ini.")
        else:
            st.warning("Prediksi model berbeda dari status aktual siswa ini.")

elif page == "Clustering K-Means":
    st.title("Clustering K-Means")
    st.write(
        "K-Means mengelompokkan siswa berdasarkan fitur selain G3. Nilai G3 "
        "hanya digunakan setelah clustering untuk membantu membaca profil cluster."
    )
    model_path = ARTIFACT_DIR / f"{dataset_slug}_kmeans.joblib"
    if not model_path.is_file():
        st.error(f"File model tidak ditemukan: {model_path}")
        st.stop()
    bundle = load_model(model_path)
    features = data.loc[:, bundle["feature_columns"]]
    cluster_labels = bundle["pipeline"].predict(features)
    clustered_data = data.assign(Cluster=cluster_labels)
    profile = clustered_data.groupby("Cluster").agg(
        jumlah_siswa=("G3", "size"),
        rata_rata_G1=("G1", "mean"),
        rata_rata_G2=("G2", "mean"),
        rata_rata_G3=("G3", "mean"),
        rata_rata_absences=("absences", "mean"),
    )
    st.subheader("Profil cluster")
    st.dataframe(profile.round(2), width="stretch")
    st.subheader("Sebaran siswa menurut nilai G1 dan G2")
    st.scatter_chart(
        clustered_data[["G1", "G2", "Cluster"]],
        x="G1",
        y="G2",
        color="Cluster",
    )
    st.download_button(
        "Unduh data dengan label cluster",
        data=clustered_data.to_csv(index=False, sep=";").encode("utf-8"),
        file_name=f"{dataset_slug}_hasil_cluster.csv",
        mime="text/csv",
    )

elif page == "Kesimpulan":
    st.title("Kesimpulan & Saran")
    results = evaluate_models(data, dataset_slug)
    best_model = results.iloc[0]
    st.success(
        f"Pada dataset {dataset_name}, model dengan F1 macro tertinggi pada "
        f"data uji adalah {best_model['Algoritma']} "
        f"({best_model['F1 macro']:.3f})."
    )
    st.markdown(
        """
        - Hasil model merupakan estimasi dari data uji, bukan jaminan untuk siswa baru.
        - K-Means adalah pengelompokan tanpa label; nomor cluster bukan peringkat.
        - Bandingkan balanced accuracy dan F1, terutama karena jumlah siswa lulus
          dan tidak lulus tidak seimbang.
        - Untuk penggunaan nyata, uji model dengan data baru dan pertimbangkan
          persetujuan serta privasi data siswa.
        """
    )
    st.subheader("Anggota tim")
    for name, student_id in TEAM:
        st.markdown(f"- **{name}** — NIM {student_id}")
