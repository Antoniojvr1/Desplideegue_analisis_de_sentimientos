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
            res_raw = analizador([user_input])
            
            # Desempaquetado seguro para evitar TypeErrors por diferencias de versiones en Hugging Face
            if isinstance(res_raw, list) and len(res_raw) > 0:
                if isinstance(res_raw[0], list):
                    resultados_raw = res_raw[0]
                else:
                    resultados_raw = res_raw
            else:
                resultados_raw = []

        if not resultados_raw:
            st.error("Hubo un error al procesar el texto con el modelo de lenguaje.")
        else:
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

            # Encontrar de forma segura el resultado con mayor puntuación
            mejor_resultado = max(resultados_raw, key=lambda x: x.get('score', 0.0))
            sentimiento_ganador = label_map.get(mejor_resultado.get('label', 'NEU'), "Neutral")
            clase_css = css_map.get(sentimiento_ganador, "neutral-box")
            confianza_ganadora = mejor_resultado.get('score', 0.0)
            
            # Mostrar Resultado principal estilizado
            st.markdown(f'<div class="sentiment-box {clase_css}">Sentimiento Detectado: {sentimiento_ganador} ({confianza_ganadora:.2%})</div>', unsafe_allow_html=True)
            
            # Inicializar los datos del gráfico asegurando que las 3 categorías estén presentes
            probabilidades_sentimientos = {
                "Positivo": 0.0,
                "Neutral": 0.0,
                "Negativo": 0.0
            }
            
            for r in resultados_raw:
                label_key = r.get('label', 'NEU')
                categoria_traducida = label_map.get(label_key, label_key)
                if categoria_traducida in probabilidades_sentimientos:
                    probabilidades_sentimientos[categoria_traducida] = r.get('score', 0.0) * 100
                
            # Convertir a DataFrame para el gráfico
            df_grafico = pd.DataFrame({
                "Sentimiento": list(probabilidades_sentimientos.keys()),
                "Porcentaje (%)": list(probabilidades_sentimientos.values())
            }).set_index("Sentimiento")
            
            # Mostrar la gráfica en la interfaz
            st.markdown("### 📊 Desglose de Probabilidades por Categoría")
            st.bar_chart(df_grafico)
