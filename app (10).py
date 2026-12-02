import streamlit as st
from transformers import pipeline

# Configuración de página
st.set_page_config(
    page_title="Analizador de Sentimientos Pro",
    page_icon="🧠",
    layout="centered"
)

# Estilo CSS personalizado (Blanco, Negro, Azul y Amarillo)
css_style = '''
<style>
.main {
    background-color: #FFFFFF;
    color: #000000;
}
h1, h2, h3 {
    color: #0F4C81 !important;
}
.stButton>button {
    background-color: #FFD700 !important;
    color: #000000 !important;
    font-weight: bold;
    border: 2px solid #0F4C81 !important;
    border-radius: 8px;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #0F4C81 !important;
    color: #FFFFFF !important;
}
.sentiment-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 20px;
}
.positive-box {
    background-color: #D4EDDA;
    color: #155724;
    border: 2px solid #C3E6CB;
}
.neutral-box {
    background-color: #FFF3CD;
    color: #856404;
    border: 2px solid #FFEEBA;
}
.negative-box {
    background-color: #F8D7DA;
    color: #721C24;
    border: 2px solid #F5C6CB;
}
</style>
'''

st.markdown(css_style, unsafe_allow_html=True)

# Cargar modelo Transformer de Hugging Face con caché
@st.cache_resource
def cargar_pipeline_sentimientos():
    return pipeline(
        "sentiment-analysis",
        model="finiteautomata/beto-sentiment-analysis",
        tokenizer="finiteautomata/beto-sentiment-analysis"
    )

with st.spinner("Cargando el modelo de lenguaje avanzado en español..."):
    analizador = cargar_pipeline_sentimientos()

# Interfaz de usuario
st.title("🧠 Analizador de Sentimientos Avanzado")
st.markdown("Escribe cualquier texto en español. Este modelo avanzado basado en **BETO** entiende sarcasmo, negaciones complejas, intensificadores y modismos generales.")

user_input = st.text_area("Escribe tu comentario aquí:", height=150, placeholder="Qué maravilla, se volvió a caer el sistema... o tal vez no es tan malo después de todo.")

if st.button("Analizar Sentimiento"):
    if user_input.strip() == "":
        st.warning("Por favor, ingresa un texto para realizar el análisis.")
    else:
        with st.spinner("Analizando matices del lenguaje..."):
            resultado_raw = analizador([user_input])[0]
            
        label_map = {
            "POS": ("Positivo", "positive-box"),
            "NEU": ("Neutral", "neutral-box"),
            "NEG": ("Negativo", "negative-box")
        }
        
        label_raw = resultado_raw["label"]
        score = resultado_raw["score"]
        
        sentimiento, clase_css = label_map.get(label_raw, ("Desconocido", "neutral-box"))
        
        # Mostrar Resultado principal estilizado
        st.markdown(f'<div class="sentiment-box {clase_css}">Sentimiento Detectado: {sentimiento} ({score:.2%})</div>', unsafe_allow_html=True)
