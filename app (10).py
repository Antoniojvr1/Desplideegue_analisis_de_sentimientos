import streamlit as st
from transformers import pipeline
import pandas as pd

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
    # Usamos return_all_scores=True para obtener las métricas de las 3 categorías simultáneamente
    return pipeline(
        "sentiment-analysis",
        model="finiteautomata/beto-sentiment-analysis",
        tokenizer="finiteautomata/beto-sentiment-analysis",
        return_all_scores=True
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
            # El analizador devuelve una lista de diccionarios con las puntuaciones de cada etiqueta
            resultados_raw = analizador([user_input])[0]
            
        # Mapeo interno de etiquetas
        label_map = {
            "POS": "Positivo",
            "NEU": "Neutral",
            "NEG": "Negativo"
        }
        
        css_map = {
            "Positivo": "positive-box",
            "Neutral": "neutral-box",
            "Negativo": "negative-box"
        }

        # Encontrar el resultado con mayor puntuación
        mejor_resultado = max(resultados_raw, key=lambda x: x['score'])
        sentimiento_ganador = label_map.get(mejor_resultado['label'], "Neutral")
        clase_css = css_map.get(sentimiento_ganador, "neutral-box")
        confianza_ganadora = mejor_resultado['score']
        
        # Mostrar Resultado principal estilizado
        st.markdown(f'<div class="sentiment-box {clase_css}">Sentimiento Detectado: {sentimiento_ganador} ({confianza_ganadora:.2%})</div>', unsafe_allow_html=True)
        
        # Preparar datos para el gráfico de barras
        datos_grafico = {
            "Sentimiento": [],
            "Porcentaje (%)": []
        }
        
        for r in resultados_raw:
            categoria_traducida = label_map.get(r['label'], r['label'])
            datos_grafico["Sentimiento"].append(categoria_traducida)
            datos_grafico["Porcentaje (%)"].append(r['score'] * 100)
            
        df_grafico = pd.DataFrame(datos_grafico).set_index("Sentimiento")
        
        # Mostrar la gráfica en la interfaz
        st.markdown("### 📊 Desglose de Probabilidades por Categoría")
        st.bar_chart(df_grafico)
