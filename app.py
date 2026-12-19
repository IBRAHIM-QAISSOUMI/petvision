from pathlib import Path
import base64
import json
import cv2
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "petvision.joblib"
UI = ROOT / "ui"
from src.paths import DATA_DIR
SAMPLES = [DATA_DIR / 'images' / name for name in
           ("Abyssinian_54.jpg", "american_bulldog_207.jpg")]


@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL)


def data_url(raw, mime):
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def reset():
    st.session_state.generation += 1
    st.session_state.example = None


def example(i):
    reset()
    st.session_state.example = i


st.set_page_config(page_title="PetVision • Chat ou chien ?", page_icon="🐾", layout="wide")
st.session_state.setdefault("generation", 0)
st.session_state.setdefault("example", None)
st.html((UI / "petvision.css").resolve())
st.html("""
<div class="flex items-center justify-between pb-5 border-b border-solid border-slate-200">
  <div class="flex gap-2 items-center text-2xl font-extrabold tracking-tight text-slate-900">
    <span class="pv-logo" aria-hidden="true"></span>
    <span>Pet<span class="text-teal-700">Vision</span></span>
  </div>
  <div class="flex items-center gap-2 text-sm font-medium text-teal-800">
    <span class="w-2 h-2 rounded-full bg-emerald-500"></span>Mode local
  </div>
</div>
<div class="text-center pt-8 pb-4 sm:pt-10 sm:pb-6">
  <div role="heading" aria-level="1" class="text-4xl sm:text-6xl font-extrabold tracking-tight text-slate-900">
    Chat ou <span class="text-teal-700">chien ?</span>
  </div>
  <div class="mt-3 text-base sm:text-lg text-slate-600">V1 optimisée · Une photo suffit pour découvrir la prédiction du modèle.</div>
</div>
""")
if not MODEL.is_file():
    st.warning("Modèle absent. Lancez python train.py avant la démonstration.")
    st.stop()

with st.container(key="studio"):
    visual, actions = st.columns([1.08, 1], gap="medium", vertical_alignment="center")
    with actions:
        with st.container(key="controls"):
            st.html('<div class="text-xl font-bold tracking-tight text-slate-900">Importer une photo</div>')
            photo = st.file_uploader("Choisir une image JPG ou PNG", type=["jpg", "jpeg", "png"],
                                     max_upload_size=10, label_visibility="collapsed",
                                     key=f"photo_{st.session_state.generation}")
            raw = photo.getvalue() if photo is not None else None
            if raw is None and st.session_state.example is not None:
                raw = SAMPLES[st.session_state.example].read_bytes()
            result = None
            if raw is not None:
                bundle = load_model(MODEL.stat().st_mtime_ns)
                try:
                    label = int(bundle["model"].predict([raw])[0])
                    result = bundle["labels"][label]
                except (ValueError, cv2.error):
                    st.error("Image illisible. Essayez un autre fichier JPG ou PNG.")
                else:
                    st.success("Prédiction : " + result, icon=":material/check_circle:")
                st.button("Nouvelle analyse", icon=":material/refresh:", on_click=reset, width="stretch")
            elif all(p.exists() for p in SAMPLES):
                st.html('<div class="flex items-center gap-3 text-sm text-slate-500"><span class="flex-1 h-px bg-slate-200"></span>Ou tester un exemple<span class="flex-1 h-px bg-slate-200"></span></div>')
                with st.container(key="examples", horizontal=True, gap="small"):
                    for i, title in enumerate(("Exemple 1", "Exemple 2")):
                        thumb = data_url(SAMPLES[i].read_bytes(), "image/jpeg")
                        st.html(f'<style>.st-key-example{i} button::before{{background-image:url("{thumb}")}}</style>')
                        st.button(title, key=f"example{i}", on_click=example, args=(i,), width="stretch")
            st.html("""
            <div class="flex gap-2 items-center justify-center text-xs text-slate-500">
            <span class="pv-lock" aria-hidden="true"></span>
            Votre photo reste sur cet ordinateur.</div>""")
    with visual:
        if result:
            src = data_url(raw, "image/png" if raw.startswith(b"\x89PNG") else "image/jpeg")
            st.html(f'<img class="pv-preview" src="{src}" alt="Photo analysée">')
        else:
            src = data_url((UI / "pets.svg").read_bytes(), "image/svg+xml")
            st.html(f'<img class="pv-art" src="{src}" alt="Un chat roux et un chien dans un jardin">')

with st.expander("Comment fonctionne PetVision ?", icon=":material/info:"):
    st.write("Le modèle SVM compare les contours (HOG), les couleurs (HSV) et les textures (LBP). Il examine aussi le centre et le reflet horizontal. "
             "Il choisit toujours entre chat et chien, même si aucun animal n’est visible.")
    st.write("Pour un meilleur résultat, choisissez une photo nette avec un seul animal bien cadré.")
    metrics_path = ROOT / "outputs/metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf8"))
        accuracy = f'{100 * metrics["test"]["accuracy"]:.2f}'.replace(".", ",")
        st.caption(f"Oxford-IIIT Pet · {accuracy} % de bonnes réponses sur {metrics['test_size']} images de test. "
                   "Ce chiffre mesure le résultat global du modèle.")

