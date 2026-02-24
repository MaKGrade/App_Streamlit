# pages/2_autompg.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# Configuration de la page
# st.set_page_config(page_title="Auto-MPG Predictor", page_icon="🚗", layout="wide")

st.title("🚗 Partie 2 - Prédiction de consommation Auto-MPG")
st.markdown("### Estimez la consommation d'un véhicule (miles per gallon)")

# Chargement des modèles
@st.cache_resource
def load_autompg_models():
    try:
        with open('models/auto-mpg.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scalers/auto-mpg-scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        st.error("❌ Modèles non trouvés. Vérifiez 'models/auto-mpg.pkl' et 'scalers/auto-mpg-scaler.pkl'")
        return None, None

model, scaler = load_autompg_models()

if model is not None:
    # Sidebar pour les inputs
    st.sidebar.header("🔧 Caractéristiques du véhicule")
    
    cylinders = st.sidebar.selectbox("Nombre de cylindres", [3, 4, 5, 6, 8])
    displacement = st.sidebar.number_input("Cylindrée (pouces cubes)", 50, 500, 200, 10)
    horsepower = st.sidebar.number_input("Puissance (chevaux)", 40, 250, 100, 5)
    weight = st.sidebar.number_input("Poids (livres)", 1500, 5500, 3000, 50)
    acceleration = st.sidebar.slider("Accélération (0-60 mph en secondes)", 8.0, 25.0, 15.0, 0.1)
    model_year = st.sidebar.slider("Année du modèle", 70, 82, 76, 1)
    origin = st.sidebar.selectbox("Origine", ["USA (1)", "Europe (2)", "Japon (3)"])
    
    # Mapping de l'origine
    origin_map = {"USA (1)": 1, "Europe (2)": 2, "Japon (3)": 3}
    origin_value = origin_map[origin]
    
    # Création du vecteur de features
    feature_names = ['cylinders', 'displacement', 'horsepower', 'weight', 
                     'acceleration', 'model_year', 'origin']
    
    input_data = np.array([[cylinders, displacement, horsepower, weight,
                            acceleration, model_year, origin_value]])
    
    input_df = pd.DataFrame(input_data, columns=feature_names)
    
    # Affichage des inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Spécifications techniques")
        st.dataframe(input_df.T.rename(columns={0: 'Valeur'}), use_container_width=True)
    
    # Prédiction
    if st.sidebar.button("🚀 Prédire la consommation", type="primary", use_container_width=True):
        # Normalisation
        input_scaled = scaler.transform(input_data)
        
        # Prédiction
        mpg_pred = model.predict(input_scaled)[0]
        l100km_pred = 235.215 / mpg_pred  # Conversion en L/100km
        
        with col2:
            st.subheader("🎯 Résultat de la prédiction")
            
            # Affichage des métriques
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Consommation (mpg)", f"{mpg_pred:.2f}")
            with col_b:
                st.metric("Consommation (L/100km)", f"{l100km_pred:.2f}")
            
            # Jauge de consommation
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=mpg_pred,
                title={'text': "MPG (Miles Per Gallon)"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [5, 50]},
                    'bar': {'color': "green" if mpg_pred > 25 else "orange" if mpg_pred > 15 else "red"},
                    'steps': [
                        {'range': [5, 15], 'color': "lightcoral"},
                        {'range': [15, 25], 'color': "khaki"},
                        {'range': [25, 50], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': mpg_pred
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Interprétation
            if mpg_pred > 30:
                st.success("✅ Véhicule très économique")
            elif mpg_pred > 20:
                st.info("🟡 Consommation moyenne")
            else:
                st.warning("🔴 Véhicule énergivore")
    
    # Section informative sur le dataset
    st.markdown("---")
    st.subheader("📊 À propos du dataset Auto-MPG")
    
    with st.expander("Voir les détails"):
        st.markdown("""
        **Source :** UCI Machine Learning Repository
        
        **Variables :**
        - **mpg** : Miles per gallon (cible)
        - **cylinders** : Nombre de cylindres
        - **displacement** : Cylindrée (pouces cubes)
        - **horsepower** : Puissance (chevaux)
        - **weight** : Poids (livres)
        - **acceleration** : Temps d'accélération 0-60 mph
        - **model_year** : Année du modèle (70-82)
        - **origin** : Origine (1=USA, 2=Europe, 3=Japon)
        
        **Métriques du meilleur modèle (Gradient Boosting) :**
        - MAE : 2.08 mpg
        - R² : 0.79
        """)

else:
    st.warning("⚠️ Veuillez vérifier que les modèles sont présents dans le dossier 'models/'")