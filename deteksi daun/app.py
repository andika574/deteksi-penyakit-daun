import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(page_title="Deteksi Penyakit Daun Durian", layout="centered")
st.title("Deteksi Penyakit Daun Durian")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
uploaded_file = st.file_uploader("Unggah foto daun durian...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Gambar Asli", use_container_width=True)
        
    results = model.predict(image, conf=conf_threshold)
    annotated_img = results[0].plot()[:, :, ::-1]  # Konversi BGR ke RGB
    
    with col2:
        st.image(annotated_img, caption="Hasil Deteksi", use_container_width=True)
        
    boxes = results[0].boxes
    if len(boxes) > 0:
        st.subheader("Detail Deteksi:")
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            st.write(f"- **{label}** (Akurasi: `{conf:.2%}`)")
    else:
        st.warning("Tidak ada objek yang terdeteksi. Coba turunkan Confidence Threshold di sidebar kiri.")