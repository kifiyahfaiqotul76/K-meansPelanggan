# ==========================================
# IMPORT LIBRARY
# ==========================================

# Streamlit digunakan untuk membuat aplikasi dashboard berbasis web.
import streamlit as st

# Pandas digunakan untuk membaca dan mengolah data dalam bentuk tabel.
import pandas as pd

# NumPy digunakan untuk operasi numerik.
import numpy as np

# Joblib digunakan untuk memuat model K-Means yang sudah disimpan.
import joblib

# Plotly Express digunakan untuk membuat grafik interaktif.
import plotly.express as px

# Digunakan untuk menghitung nilai Silhouette Score.
from sklearn.metrics import silhouette_score


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

# Mengatur judul tab browser, ikon aplikasi, dan tata letak halaman.
st.set_page_config(
    page_title="Dashboard K-Means Wholesale",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# WARNA DAN STYLE
# ==========================================

# Mengatur tampilan dashboard menggunakan CSS.
# Pengaturan meliputi warna latar, sidebar, judul, dan footer.
st.markdown("""
<style>
    .stApp {
        background-color: #f5f8f6;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #104b3d, #0b382f);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .header-box {
        background: linear-gradient(110deg, #104b3d, #21866c);
        padding: 38px 42px;
        border-radius: 18px;
        margin-bottom: 30px;
        color: white;
        box-shadow: 0 5px 16px rgba(16, 75, 61, 0.12);
    }

    .header-label {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        color: #d5eee5;
        margin-bottom: 22px;
    }

    .header-title {
        font-size: 34px;
        font-weight: 750;
        color: white;
        margin: 0 0 16px 0;
    }

    .header-description {
        font-size: 16px;
        line-height: 1.7;
        color: #e8f5ef;
        margin: 0;
    }

    .section-title {
        color: #145743;
        font-size: 23px;
        font-weight: 700;
        margin-top: 22px;
        margin-bottom: 10px;
    }

    .metric-card {
        background: white;
        border: 1px solid #e4ebe7;
        border-radius: 13px;
        padding: 20px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.035);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4ebe7;
        border-radius: 13px;
        padding: 18px 20px;
    }

    div[data-testid="stMetricLabel"] {
        color: #59665f;
    }

    div[data-testid="stMetricValue"] {
        color: #145743;
        font-weight: 700;
    }

    .footer {
        text-align: center;
        color: #87938c;
        font-size: 13px;
        border-top: 1px solid #dce5df;
        padding-top: 22px;
        margin-top: 45px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT DATA DAN MODEL
# ==========================================

# Menyimpan model di cache agar tidak perlu dimuat ulang
# setiap aplikasi mengalami proses rerun.
@st.cache_resource
def load_model():
    return joblib.load("model_kmeans_wholesale.pkl")


# Menyimpan hasil pembacaan CSV di cache agar pemuatan data lebih efisien.
@st.cache_data
def load_data():
    hasil = pd.read_csv("hasil_clustering.csv")
    rata = pd.read_csv("rata_rata_cluster.csv")
    return hasil, rata


# Memuat model yang sudah dilatih sebelumnya.
paket_model = load_model()

# Memuat data hasil clustering dan rata-rata setiap cluster.
hasil_clustering, rata_rata_cluster = load_data()

# Mengambil model K-Means, scaler, dan daftar fitur dari file PKL.
model = paket_model["model"]
scaler = paket_model["scaler"]
fitur = paket_model["fitur"]


# ==========================================
# VALIDASI DATA
# ==========================================

# Memastikan kolom Cluster tersedia pada data hasil clustering.
if "Cluster" not in hasil_clustering.columns:
    st.error("Kolom Cluster tidak ditemukan pada hasil_clustering.csv.")
    st.stop()


# Memastikan seluruh fitur yang dibutuhkan model tersedia.
fitur_tersedia = [
    kolom for kolom in fitur
    if kolom in hasil_clustering.columns
]

# Jika jumlah fitur tidak lengkap, aplikasi dihentikan.
if len(fitur_tersedia) != 6:
    st.error("Enam atribut fitur tidak ditemukan secara lengkap pada data.")
    st.stop()


# ==========================================
# PERHITUNGAN EVALUASI CLUSTERING
# ==========================================

# Mengambil enam atribut numerik yang digunakan dalam clustering.
X = hasil_clustering[fitur_tersedia]

# Menstandarkan data menggunakan scaler yang sama dengan saat model dilatih.
X_standar = scaler.transform(X)

# Mengambil label cluster dari data.
# Nomor cluster dikurangi satu agar indeks dimulai dari 0.
label = hasil_clustering["Cluster"].astype(int).to_numpy() - 1

# Mengambil nilai SSE atau WCSS dari model K-Means.
nilai_sse = model.inertia_

# Menghitung Silhouette Score berdasarkan data standar dan label cluster.
nilai_silhouette = silhouette_score(X_standar, label)

# Menghitung jumlah seluruh pelanggan.
jumlah_data = len(hasil_clustering)

# Menghitung jumlah cluster yang terbentuk.
jumlah_cluster = hasil_clustering["Cluster"].nunique()


# ==========================================
# SIDEBAR
# ==========================================

# Membuat bagian sidebar yang berisi navigasi dan informasi aplikasi.
with st.sidebar:

    st.markdown("""
    <div style="padding: 25px 0 20px 0;">
        <h2 style="color:white;">📊 K-MEANS</h2>
        <p style="color:#d5eee5;">Wholesale Customers Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### NAVIGASI MENU")

    # Membuat pilihan menu untuk berpindah halaman dashboard.
    halaman = st.radio(
        "Pilih halaman",
        ["Ringkasan", "Analisis Cluster", "Data Pelanggan"],
        label_visibility="collapsed"
    )

    st.divider()

    # Menampilkan informasi metode dan dataset.
    st.markdown("**Metode:** K-Means")
    st.markdown("**Dataset:** Wholesale Customers")
    st.markdown(f"**Jumlah Cluster:** {jumlah_cluster}")
    st.markdown(f"**Jumlah Atribut:** {len(fitur_tersedia)}")

    st.divider()

    st.caption("Dashboard Tugas Akhir SPK")


# ==========================================
# HEADER UTAMA
# ==========================================

# Menampilkan judul dan deskripsi utama dashboard.
st.markdown("""
<div class="header-box">
    <div class="header-label">MACHINE LEARNING • DATA ANALYSIS</div>
    <h1 class="header-title">Dashboard Klasterisasi Pelanggan</h1>
    <p class="header-description">
        Analisis pola pengeluaran pelanggan berdasarkan enam kategori
        produk menggunakan metode K-Means pada dataset Wholesale Customers.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# HALAMAN RINGKASAN
# ==========================================

# Menampilkan halaman ringkasan ketika menu Ringkasan dipilih.
if halaman == "Ringkasan":

    st.markdown(
        '<div class="section-title">Ringkasan Hasil Clustering</div>',
        unsafe_allow_html=True
    )

    # Membagi tampilan menjadi dua kolom.
    col1, col2 = st.columns(2)

    # Menampilkan jumlah seluruh pelanggan.
    with col1:
        st.metric("Total Pelanggan", f"{jumlah_data:,}")

    # Menampilkan jumlah cluster yang terbentuk.
    with col2:
        st.metric("Jumlah Cluster", jumlah_cluster)

    # Membagi tampilan metrik menjadi dua kolom berikutnya.
    col3, col4 = st.columns(2)

    # Menampilkan nilai SSE.
    with col3:
        st.metric("SSE", f"{nilai_sse:,.2f}")

    # Menampilkan nilai Silhouette Score.
    with col4:
        st.metric("Silhouette Score", f"{nilai_silhouette:.4f}")

    st.markdown(
        '<div class="section-title">Distribusi Anggota Cluster</div>',
        unsafe_allow_html=True
    )

    # Menghitung jumlah pelanggan pada masing-masing cluster.
    distribusi = (
        hasil_clustering["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    # Mengubah nama kolom agar lebih mudah dipahami.
    distribusi.columns = ["Cluster", "Jumlah Pelanggan"]

    # Menambahkan tulisan Cluster pada setiap nomor cluster.
    distribusi["Cluster"] = distribusi["Cluster"].apply(
        lambda x: f"Cluster {x}"
    )

    # Membuat grafik batang untuk menampilkan jumlah pelanggan setiap cluster.
    fig_distribusi = px.bar(
        distribusi,
        x="Cluster",
        y="Jumlah Pelanggan",
        text="Jumlah Pelanggan",
        color="Cluster",
        color_discrete_sequence=["#176b55", "#36a985", "#91cdb5"],
        template="plotly_white"
    )

    # Mengatur posisi label angka pada grafik.
    fig_distribusi.update_traces(
        textposition="outside",
        marker_line_width=0
    )

    # Mengatur tampilan grafik.
    fig_distribusi.update_layout(
        showlegend=False,
        height=400,
        xaxis_title="Kelompok Pelanggan",
        yaxis_title="Jumlah Pelanggan",
        margin=dict(l=20, r=20, t=35, b=20),
        yaxis=dict(rangemode="tozero"),
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    # Menampilkan grafik distribusi pada dashboard.
    st.plotly_chart(fig_distribusi, use_container_width=True)


# ==========================================
# HALAMAN ANALISIS CLUSTER
# ==========================================

# Menampilkan halaman analisis ketika menu Analisis Cluster dipilih.
elif halaman == "Analisis Cluster":

    st.markdown(
        '<div class="section-title">Analisis Karakteristik Cluster</div>',
        unsafe_allow_html=True
    )

    # Memberikan keterangan mengenai grafik yang ditampilkan.
    st.write(
        "Visualisasi berikut membandingkan rata-rata pengeluaran pelanggan "
        "pada enam kategori produk di setiap cluster."
    )

    # Memastikan kolom Cluster tersedia pada tabel rata-rata.
    if "Cluster" not in rata_rata_cluster.columns:
        st.error("Kolom Cluster tidak ditemukan pada rata_rata_cluster.csv.")
        st.stop()

    # Memilih kolom fitur yang tersedia pada tabel rata-rata cluster.
    kolom_rata = [
        kolom for kolom in fitur_tersedia
        if kolom in rata_rata_cluster.columns
    ]

    # Menyalin tabel rata-rata agar data awal tidak berubah.
    rata_plot = rata_rata_cluster.copy()

    # Mengubah nomor cluster menjadi tulisan Cluster 1, Cluster 2, dan seterusnya.
    rata_plot["Cluster"] = rata_plot["Cluster"].apply(
        lambda x: f"Cluster {int(x)}"
    )

    # Mengubah bentuk tabel menjadi format panjang agar dapat divisualisasikan.
    rata_long = rata_plot.melt(
        id_vars="Cluster",
        value_vars=kolom_rata,
        var_name="Kategori Produk",
        value_name="Rata-rata Pengeluaran"
    )

    # Membuat grafik batang untuk membandingkan rata-rata pengeluaran
    # pada enam kategori produk di setiap cluster.
    fig_rata = px.bar(
        rata_long,
        x="Kategori Produk",
        y="Rata-rata Pengeluaran",
        color="Cluster",
        barmode="group",
        color_discrete_sequence=["#176b55", "#36a985", "#91cdb5"],
        template="plotly_white",
        height=480
    )

    # Mengatur tampilan grafik perbandingan.
    fig_rata.update_layout(
        xaxis_title="Kategori Produk",
        yaxis_title="Rata-rata Pengeluaran",
        legend_title="Kelompok Pelanggan",
        margin=dict(l=20, r=20, t=35, b=20),
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    # Menampilkan grafik karakteristik cluster.
    st.plotly_chart(fig_rata, use_container_width=True)

    st.markdown("### Tabel Rata-rata Pengeluaran")

    # Menampilkan tabel rata-rata pengeluaran setiap cluster.
    # Angka dibulatkan menjadi dua angka desimal.
    st.dataframe(
        rata_rata_cluster.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Jumlah Anggota Setiap Cluster")

    # Menghitung dan menampilkan jumlah anggota pada setiap cluster.
    st.dataframe(
        (
            hasil_clustering["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Jumlah Pelanggan")
        ),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# HALAMAN DATA PELANGGAN
# ==========================================

# Menampilkan halaman data pelanggan ketika menu Data Pelanggan dipilih.
elif halaman == "Data Pelanggan":

    st.markdown(
        '<div class="section-title">Data Hasil Clustering Pelanggan</div>',
        unsafe_allow_html=True
    )

    # Memberikan informasi mengenai fitur pada halaman data pelanggan.
    st.write(
        "Lihat dan filter data pelanggan berdasarkan hasil pengelompokan "
        "menggunakan metode K-Means."
    )

    # Membuat dropdown untuk memilih data berdasarkan cluster.
    pilihan_cluster = st.selectbox(
        "Filter berdasarkan Cluster",
        ["Semua Cluster", "Cluster 1", "Cluster 2", "Cluster 3"]
    )

    # Menyalin seluruh data hasil clustering.
    data_tampil = hasil_clustering.copy()

    # Jika pengguna memilih cluster tertentu,
    # data akan difilter sesuai nomor cluster yang dipilih.
    if pilihan_cluster != "Semua Cluster":

        # Mengambil nomor cluster dari pilihan pengguna.
        nomor_cluster = int(pilihan_cluster.split()[-1])

        # Menampilkan hanya data pelanggan dari cluster terpilih.
        data_tampil = data_tampil[
            data_tampil["Cluster"] == nomor_cluster
        ]

    # Membagi tampilan metrik menjadi dua kolom.
    col1, col2 = st.columns(2)

    # Menampilkan jumlah data yang sedang ditampilkan.
    with col1:
        st.metric("Jumlah Data Ditampilkan", f"{len(data_tampil):,}")

    # Menampilkan jumlah cluster pada data yang sedang ditampilkan.
    with col2:
        st.metric("Jumlah Cluster", data_tampil["Cluster"].nunique())

    # Menampilkan tabel data pelanggan.
    st.dataframe(
        data_tampil,
        use_container_width=True,
        hide_index=True
    )

    # Mengubah data yang sedang ditampilkan menjadi file CSV.
    csv = data_tampil.to_csv(index=False).encode("utf-8")

    # Menyediakan tombol untuk mengunduh data hasil clustering.
    st.download_button(
        label="⬇️ Download Data CSV",
        data=csv,
        file_name="data_hasil_clustering.csv",
        mime="text/csv"
    )


# ==========================================
# FOOTER
# ==========================================

# Menampilkan informasi penutup pada bagian bawah dashboard.
st.markdown("""
<div class="footer">
    Dashboard Klasterisasi Pelanggan |
    Metode K-Means | Dataset Wholesale Customers
</div>
""", unsafe_allow_html=True)