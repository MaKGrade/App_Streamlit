# pages/1_census.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px

# Configuration de la page
# st.set_page_config(page_title="Census Classifier", page_icon="📊", layout="wide")

# Titre
st.title("📊 Partie 1 - Classification Census")
st.markdown("### Prédiction des classes de revenu (>50K vs ≤50K)")

# Chargement des modèles
@st.cache_resource
def load_census_models():
    """Charge le modèle et le scaler pour Census"""
    try:
        with open('models/census.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scalers/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        st.error("❌ Modèles non trouvés. Veuillez vérifier les chemins 'models/census.pkl' et 'scalers/scaler.pkl'")
        return None, None

model, scaler = load_census_models()

if model is not None:
    # Sidebar pour les inputs
    st.sidebar.header("🔧 Caractéristiques du comté")
    st.sidebar.markdown("Ajustez les paramètres ci-dessous :")
    
    # Définition des plages pour chaque variable (à adapter selon vos données)
    professional = st.sidebar.slider("% de professions libérales", 0.0, 100.0, 30.0, 0.1)
    unemployment = st.sidebar.slider("Taux de chômage (%)", 0.0, 30.0, 5.0, 0.1)
    poverty = st.sidebar.slider("Taux de pauvreté (%)", 0.0, 50.0, 15.0, 0.1)
    service = st.sidebar.slider("% d'emplois de service", 0.0, 50.0, 18.0, 0.1)
    office = st.sidebar.slider("% d'emplois de bureau", 0.0, 50.0, 23.0, 0.1)
    construction = st.sidebar.slider("% d'emplois dans la construction", 0.0, 30.0, 8.0, 0.1)
    production = st.sidebar.slider("% d'emplois dans la production", 0.0, 40.0, 12.0, 0.1)
    income = st.sidebar.slider("Revenu moyen ($)", 20000, 120000, 50000, 1000)
    total_pop = st.sidebar.slider("Population totale", 1000, 10000000, 100000, 1000)
    
    # Organisation des features dans l'ordre attendu par le modèle
    # À adapter selon l'ordre des features dans votre modèle
    feature_names = ['Professional', 'Unemployment', 'Poverty', 'Service', 
                     'Office', 'Construction', 'Production', 'Income', 'TotalPop']
    
    input_data = np.array([[professional, unemployment, poverty, service,
                            office, construction, production, income, total_pop]])
    
    # Création du DataFrame pour affichage
    input_df = pd.DataFrame(input_data, columns=feature_names)
    
    # Affichage des inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Caractéristiques saisies")
        st.dataframe(input_df.T.rename(columns={0: 'Valeur'}), use_container_width=True)
    
    # Prédiction
    if st.sidebar.button("🚀 Prédire", type="primary", use_container_width=True):
        # Normalisation des données
        input_scaled = scaler.transform(input_data)
        
        # Prédiction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        with col2:
            st.subheader("🎯 Résultat de la prédiction")
            
            # Affichage du résultat avec un style conditionnel
            if prediction == 1:
                st.success(f"### Revenu > 50K$")
                st.metric("Probabilité", f"{probability[1]:.2%}")
            else:
                st.info(f"### Revenu ≤ 50K$")
                st.metric("Probabilité", f"{probability[0]:.2%}")
            
            # Jauge de probabilité
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability[1] * 100,
                title={'text': "Probabilité >50K (%)"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 100], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    # Section d'analyse des features importantes
    st.markdown("---")
    st.subheader("🔍 Importance des variables")
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            'Variable': feature_names[:len(importances)],
            'Importance': importances
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(imp_df, x='Importance', y='Variable', orientation='h',
                     title="Importance des variables dans la décision",
                     color='Importance', color_continuous_scale='Blues')
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("""
        **Interprétation :** 
        - Plus une barre est longue, plus la variable influence la prédiction
        - Les variables comme Professional, Income et Unemployment sont généralement les plus importantes
        """)

else:
    st.warning("⚠️ Veuillez vérifier que les modèles sont présents dans le dossier 'models/'")