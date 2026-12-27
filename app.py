import html
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.predict import load_models, predict_both

st.set_page_config(page_title="Sentimently | Analisis Sentimen Bank Digital",
                   page_icon="💬", layout="wide")

APPS = ["Jago", "Aladin", "Byond"]
MODELS = ["BiLSTM", "IndoBERT"]
MAX_ROWS = 500
WEIGHTS = {"BiLSTM": 0.1, "IndoBERT": 0.9}  # bobot terbaik di data validasi
# label: (warna teks, warna latar, ikon, penjelasan)
STYLE = {
    "positif": ("#15803D", "#ECFDF3", "😊", "Ulasan ini cenderung berisi kepuasan atau pujian."),
    "netral": ("#A16207", "#FEF9E7", "😐", "Ulasan ini cenderung berisi informasi, tanpa pujian atau keluhan yang kuat."),
    "negatif": ("#B91C1C", "#FEF2F2", "☹️", "Ulasan ini cenderung berisi keluhan atau kekecewaan."),
}
EXAMPLES = {
    "Contoh pujian": "Aplikasinya mudah dipakai, transfer cepat, dan tampilannya bagus.",
    "Contoh keluhan": "Sudah tiga kali gagal login, saldo terpotong tapi transaksi tidak masuk.",
    "Contoh pertanyaan": "Apakah bisa buka rekening tanpa datang ke kantor cabang?",
}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700;800&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');
.stApp {background:#F4F1FF radial-gradient(#D9D2F5 1.2px, transparent 1.2px); background-size:22px 22px; color:#1E1446;}
.stApp p,.stApp label,.stApp button,.stApp textarea {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp h1,.stApp h2,.stApp h3 {font-family:'Bricolage Grotesque',sans-serif;}
.block-container {max-width:1040px; padding-top:2rem;}
#MainMenu, footer {visibility:hidden;}
.top {display:flex; flex-wrap:wrap; gap:24px; align-items:center; justify-content:space-between;
  background:#2E1A6B; border-radius:28px; padding:38px; margin-bottom:22px; box-shadow:8px 8px 0 #FFB84D;}
.top h1 {color:#fff; font-size:48px; line-height:1.05; margin:0; padding:0; max-width:520px;}
.top p {color:#DDD6FE; margin:14px 0 0; max-width:460px;}
.bubbles {display:flex; flex-direction:column; gap:12px; width:270px;}
.bubble {padding:12px 16px; border-radius:18px 18px 18px 4px; font-weight:700; font-size:14px;
  color:#1E1446; animation:float 5s ease-in-out infinite;}
.bubble:nth-child(1) {background:#86EFAC; transform:rotate(-3deg);}
.bubble:nth-child(2) {background:#FDE68A; margin-left:34px; animation-delay:.8s;}
.bubble:nth-child(3) {background:#FDA4AF; margin-left:8px; animation-delay:1.6s;}
@keyframes float {50% {translate:0 -6px;}}
@media (prefers-reduced-motion:reduce) {.bubble {animation:none;}}
@media (max-width:640px) {.top {padding:24px;} .top h1 {font-size:32px;}}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#fff; border:2px solid #2E1A6B; border-radius:30px; padding:6px 18px;}
.stTabs [aria-selected="true"] {background:#FFB84D;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
.stButton > button {border:2px solid #2E1A6B; border-radius:14px; min-height:46px; font-weight:700; box-shadow:3px 3px 0 #2E1A6B;}
.stButton > button:active {box-shadow:none; transform:translate(3px,3px);}
.stTextArea textarea {background:#fff; color:#1E1446; font-size:16px;}
.verdict {display:flex; gap:22px; align-items:center; border:2px solid #2E1A6B; border-radius:24px;
  padding:26px; margin:10px 0 20px; box-shadow:6px 6px 0 #2E1A6B;}
.face {font-size:72px; line-height:1;}
.verdict h2 {margin:0; padding:0; font-size:34px;}
.verdict p {margin:6px 0 0; color:#334155;}
.donut {width:128px; height:128px; border-radius:50%; margin:6px auto 16px; display:grid; place-items:center;}
.donut b {width:94px; height:94px; border-radius:50%; background:#fff; display:grid; place-items:center; font-size:22px; color:#1E1446;}
.bar {background:#EDE9FE; height:10px; border-radius:10px; margin:4px 0 12px;}
.bar div {height:10px; border-radius:10px;}
.row {display:flex; justify-content:space-between; font-size:14px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_models():
    return load_models()


def analyze(text):
    """Mengembalikan {nama_model: (label, probabilitas)}."""
    raw = predict_both(text, get_models())
    return {m: (str(raw[m]["prediksi"]).lower(), raw[m]["probabilitas"]) for m in MODELS}


def final_label(result):
    """Gabungan berbobot probabilitas kedua model, lalu ambil kelas tertinggi."""
    return max(STYLE, key=lambda k: sum(WEIGHTS[m] * float(result[m][1].get(k, 0)) for m in MODELS))


def verdict(title, text, color, background):
    face, title = title.split(" ", 1)
    st.markdown(f'<div class="verdict" style="background:{background};"><div class="face">{face}</div>'
                f'<div><h2 style="color:{color};">{title}</h2><p>{text}</p></div></div>',
                unsafe_allow_html=True)


def model_card(name, label, probs):
    values = {k: max(0.0, min(float(probs.get(k, 0)), 100.0)) for k in STYLE}
    top = values.get(label, 0)
    main = STYLE.get(label, STYLE["netral"])[0]
    with st.container(border=True):
        st.markdown(f"**{name}** membaca: {html.escape(label)}")
        st.markdown(f'<div class="donut" style="background:conic-gradient({main} {top}%,#EDE9FE 0);">'
                    f'<b>{top:.0f}%</b></div>', unsafe_allow_html=True)
        for key, value in values.items():
            color, _, icon, _ = STYLE[key]
            st.markdown(f'<div class="row"><span>{icon} {key.capitalize()}</span><b>{value:.1f}%</b></div>'
                        f'<div class="bar"><div style="width:{value}%;background:{color};"></div></div>',
                        unsafe_allow_html=True)


def use_example(text):
    st.session_state["review_input"] = text
    st.session_state.pop("result", None)


st.markdown('<div class="top"><div><h1>Apa kata mereka tentang bank digitalmu?</h1>'
            '<p>Sentimently menganalisis ulasan aplikasi Jago, Aladin, dan Byond, lalu '
            'mengelompokkannya ke dalam sentimen positif, netral, atau negatif.</p></div><div class="bubbles">'
            '<div class="bubble">😊 “Transfernya cepat banget!”</div>'
            '<div class="bubble">😐 “Bisa daftar dari HP?”</div>'
            '<div class="bubble">☹️ “Kok gagal login terus…”</div></div></div>',
            unsafe_allow_html=True)

tab_one, tab_many, tab_help, tab_perf = st.tabs(["🔍 Cek satu ulasan", "📊 Rekap banyak ulasan", "📖 Panduan", "📈 Performa model"])

# ---------- SATU ULASAN ----------
with tab_one:
    app_name = st.radio("Aplikasi yang diulas", APPS, horizontal=True)

    st.caption("Belum punya ulasan? Coba salah satu contoh.")
    for col, (title, text) in zip(st.columns(3), EXAMPLES.items()):
        col.button(title, on_click=use_example, args=(text,), use_container_width=True)

    review = st.text_area("Tulis atau tempel ulasan", key="review_input", height=130,
                          max_chars=1000, placeholder="Contoh: Transfernya cepat, tapi sering keluar sendiri.")

    if st.button("Analisis ulasan", type="primary"):
        st.session_state.pop("result", None)
        if not review.strip():
            st.warning("Kotak ulasan masih kosong. Tulis ulasan, lalu klik Analisis ulasan.")
        else:
            try:
                with st.spinner("Sedang menganalisis…"):
                    st.session_state["result"] = (app_name, review, analyze(review))
            except Exception as error:
                st.error("Ulasan belum bisa dianalisis. Coba lagi beberapa saat.")
                with st.expander("Detail teknis"):
                    st.exception(error)

    if "result" in st.session_state:
        saved_app, saved_review, result = st.session_state["result"]
        labels = [result[m][0] for m in MODELS]
        st.divider()
        st.caption(f"Hasil untuk ulasan {saved_app}:")
        st.text(saved_review)

        final = final_label(result)
        color, background, icon, desc = STYLE[final]
        note = ("Kedua model sepakat." if labels[0] == labels[1]
                else "Kesimpulan diambil dari gabungan kedua model (IndoBERT 90%, BiLSTM 10%).")
        verdict(f"{icon} Sentimen {final}", f"{desc} {note}", color, background)

        st.markdown("**Seberapa yakin tiap model?**")
        for col, name in zip(st.columns(2), MODELS):
            with col:
                model_card(name, *result[name])

# ---------- BANYAK ULASAN ----------
with tab_many:
    st.write("Unggah file CSV berisi kolom **ulasan**. Tambahkan kolom **aplikasi** "
             "jika ingin membandingkan Jago, Aladin, dan Byond.")
    st.download_button("Unduh contoh file",
                       "aplikasi,ulasan\nJago,Transfer cepat dan mudah\nAladin,Sering gagal login\n",
                       "contoh_ulasan.csv", "text/csv")
    file = st.file_uploader("File CSV", type="csv")

    if file is None:
        st.session_state.pop("batch", None)
    elif st.button("Analisis semua ulasan", type="primary"):
        st.session_state.pop("batch", None)
        try:
            header = file.readline().decode("utf-8-sig")
            file.seek(0)
            data = pd.read_csv(file, sep=";" if ";" in header else ",", encoding="utf-8-sig")
            data.columns = data.columns.str.strip().str.lower()
            if "ulasan" not in data.columns:
                st.error("Kolom ulasan tidak ditemukan. Ubah judul kolom teks menjadi ulasan.")
            else:
                data = data.dropna(subset=["ulasan"])
                data = data[data["ulasan"].astype(str).str.strip() != ""]
                if len(data) > MAX_ROWS:
                    st.warning(f"Hanya {MAX_ROWS} ulasan pertama yang dianalisis.")
                    data = data.head(MAX_ROWS)
                if data.empty:
                    st.warning("File tidak berisi ulasan.")
                else:
                    progress = st.progress(0.0, text="Menganalisis ulasan…")
                    rows = []
                    for i, (_, item) in enumerate(data.iterrows(), start=1):
                        result = analyze(str(item["ulasan"]))
                        first, second = (result[m][0] for m in MODELS)
                        app = item.get("aplikasi")
                        rows.append({
                            "Aplikasi": str(app).strip().title() if pd.notna(app) else "Tidak disebut",
                            "Ulasan": str(item["ulasan"]),
                            "BiLSTM": first.capitalize(),
                            "IndoBERT": second.capitalize(),
                            "Kesimpulan": final_label(result).capitalize(),
                        })
                        progress.progress(i / len(data), text=f"{i} dari {len(data)} ulasan")
                    progress.empty()
                    st.session_state["batch"] = pd.DataFrame(rows)
        except Exception as error:
            st.error("File belum bisa diproses. Pastikan formatnya CSV (UTF-8).")
            with st.expander("Detail teknis"):
                st.exception(error)

    if "batch" in st.session_state:
        batch = st.session_state["batch"]
        order = ["Positif", "Netral", "Negatif"]
        counts = batch["Kesimpulan"].value_counts()
        for col, name in zip(st.columns(3), order):
            n = int(counts.get(name, 0))
            col.metric(name, n, f"{n / len(batch):.0%} dari total", delta_color="off")
        st.markdown("**Jumlah ulasan per aplikasi**")
        chart = pd.crosstab(batch["Aplikasi"], batch["Kesimpulan"]).reindex(columns=order, fill_value=0)
        st.bar_chart(chart, color=["#15803D", "#D9A406", "#B91C1C"])
        st.dataframe(batch, use_container_width=True, hide_index=True)
        st.download_button("Unduh hasil", batch.to_csv(index=False).encode("utf-8-sig"),
                           "hasil_sentimen.csv", "text/csv")

# ---------- PANDUAN ----------
with tab_help:
    st.subheader("Arti hasil")
    for key, (_, _, icon, desc) in STYLE.items():
        st.markdown(f"{icon} **{key.capitalize()}**: {desc}")
    st.markdown("Kesimpulan akhir menggabungkan IndoBERT (bobot 90%) dan BiLSTM (bobot 10%).")
    st.subheader("Tentang model")
    st.markdown("**BiLSTM** membaca urutan kata dari depan dan belakang.\n\n"
                "**IndoBERT** adalah model bahasa yang sudah dilatih awal dengan teks berbahasa Indonesia.")
    st.info("Hasil adalah perkiraan otomatis dan bisa keliru, misalnya pada sindiran atau singkatan.")

# ---------- PERFORMA MODEL ----------
with tab_perf:
    folder = Path(__file__).resolve().parent / "models"
    # Angka dari output notebook (data uji). Perbarui jika model dilatih ulang.
    columns = ["Accuracy", "Precision", "Recall", "F1 (macro)", "Positif", "Netral", "Negatif"]
    scores = pd.DataFrame.from_dict({
        "BiLSTM": [0.8067, 0.6804, 0.7357, 0.6687, 0.9193, 0.2841, 0.8028],
        "IndoBERT": [0.8449, 0.6900, 0.7404, 0.6948, 0.9331, 0.3032, 0.8480],
        "Ensemble": [0.8450, 0.6914, 0.7435, 0.6962, 0.9329, 0.3073, 0.8485],
    }, orient="index", columns=columns)
    names = {"bilstm": "BiLSTM", "indobert": "IndoBERT", "ensemble": "Ensemble"}
    percent = scores.apply(lambda col: col.map("{:.2%}".format))

    st.subheader("Perbandingan pada data uji")
    st.caption("Diukur pada 12.583 ulasan yang tidak dipakai untuk melatih model.")
    st.dataframe(percent[columns[:4]], use_container_width=True)
    st.bar_chart(scores[columns[:4]].T, color=["#A78BFA", "#2E1A6B", "#F59E0B"], stack=False)

    st.info("Ulasan netral paling sulit dikenali karena jumlah datanya jauh lebih sedikit. "
            "Ensemble hanya sedikit lebih baik daripada IndoBERT.")

    images = [(name, folder / f"cm_{key}.png") for key, name in names.items()]
    images = [(name, path) for name, path in images if path.exists()]
    if images:
        st.subheader("Confusion matrix")
        for col, (name, path) in zip(st.columns(len(images)), images):
            col.image(str(path), caption=name)

    with st.expander("Arti istilah"):
        st.markdown("**Accuracy**: persentase seluruh ulasan yang sentimennya diprediksi dengan benar.\n\n"
                    "**Precision**: dari semua ulasan yang diprediksi sebagai suatu sentimen, persentase yang memang benar bersentimen tersebut.\n\n"
                    "**Recall**: dari semua ulasan yang sebenarnya memiliki suatu sentimen, persentase yang berhasil dikenali oleh model.\n\n"
                    "**F1**: nilai yang menggabungkan precision dan recall untuk menunjukkan keseimbangan keduanya.")

st.divider()
st.caption("Analisis Sentimen Ulasan Aplikasi Bank Digital Indonesia (Jago, Aladin, Byond) "
           "menggunakan BiLSTM dan IndoBERT Berbasis Web.\n\n"
           "Richa Cinta Sari - 202310370311262")