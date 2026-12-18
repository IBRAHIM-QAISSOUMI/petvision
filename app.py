from pathlib import Path

import cv2
import joblib
import streamlit as st

MODEL = Path(__file__).resolve().parent / "models" / "petvision.joblib"


@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL)


st.set_page_config(page_title="PetVision", page_icon="🐾")
st.title("PetVision • Chat ou chien ?")
st.write("Choisissez une photo avec un seul animal bien visible.")
if not MODEL.is_file():
    st.warning("Lancez python train.py avant la démonstration.")
    st.stop()

photo = st.file_uploader("Votre photo", type=["jpg", "jpeg", "png"])
if photo is not None:
    bundle = load_model(MODEL.stat().st_mtime_ns)
    raw = photo.getvalue()
    try:
        label = bundle["model"].predict([raw])[0]
    except (ValueError, cv2.error):
        st.error("Image illisible. Essayez une autre photo.")
    else:
        st.image(raw, width=360)
        st.success("Prédiction : " + bundle["labels"][int(label)])
        st.caption("Modèle : " + bundle["best"] +
                   " • Le modèle choisit toujours entre chat et chien.")
