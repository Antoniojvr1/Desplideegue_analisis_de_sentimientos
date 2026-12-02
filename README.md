# Desplideegue_analisis_de_sentimientos

# Analizador de Sentimientos con Streamlit

Este repositorio contiene un sistema interactivo de análisis de sentimientos entrenado con el algoritmo de Regresión Logística y TF-IDF sobre el dataset de reseñas de IMDB.

## Estructura del Proyecto

```bash
analizador-sentimientos/
├── app.py                     # Aplicación web interactiva en Streamlit
├── requirements.txt           # Dependencias necesarias para ejecutar la app
├── modelo_sentimientos.joblib # Pipeline optimizado exportado
├── entrenamiento.ipynb        # Copia de este cuaderno de Google Colab
└── README.md                  # Documentación del proyecto
```

## Instalación y Despliegue Local

1. Clonar el repositorio:
```bash
git clone <url_de_tu_repositorio>
cd analizador-sentimientos
```

2. Instalar los requerimientos:
```bash
pip install -r requirements.txt
```

3. Ejecutar la aplicación de Streamlit:
```bash
streamlit run app.py
```
