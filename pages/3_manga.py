# pages/3_manga.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os

# Configuration de la page
# st.set_page_config(page_title="Manga Sales Predictor", page_icon="📚", layout="wide")

st.title("📚 Partie 3 - Prédiction des ventes de mangas")
st.markdown("### Estimez le potentiel commercial d'un manga")

# Chargement du modèle
@st.cache_resource
def load_manga_model():
    try:
        with open('models/manga_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("❌ Modèle non trouvé. Vérifiez 'models/manga_model.pkl'")
        return None

model = load_manga_model()

# Chargement des données pour référence
@st.cache_data
def load_manga_data():
    try:
        df = pd.read_csv('best-selling-manga.csv', encoding='utf-8')
        return df
    except:
        return None

df_manga = load_manga_data()

if model is not None:
    # Sidebar pour les inputs
    st.sidebar.header("🔧 Caractéristiques du manga")
    
    # Organisation en deux colonnes dans la sidebar
    with st.sidebar:
        volumes = st.number_input("📖 Nombre de volumes", 1, 200, 20, 1)
        start_year = st.number_input("📅 Année de début", 1980, 2025, 2020, 1)
        ongoing = st.checkbox("🔄 Série en cours ?", True)
        
        demographic = st.selectbox(
            "👥 Démographie",
            ["Shōnen", "Seinen", "Shōjo", "Josei", "Children"]
        )
        
        publisher = st.selectbox(
            "🏢 Éditeur",
            ["Shueisha", "Kodansha", "Shogakukan", "Akita Shoten", "Hakusensha"]
        )
    
    # Calcul des features dérivées
    end_year = 2024 if ongoing else start_year + 5  # Estimation si terminée
    publication_years = end_year - start_year
    
    # Création du DataFrame pour la prédiction
    # Note : L'ordre et le nom des colonnes doivent correspondre à ceux utilisés lors de l'entraînement
    input_dict = {
        'No. of collected volumes': volumes,
        'publication_years': publication_years,
        'start_year': start_year,
        'ongoing': 1 if ongoing else 0,
        'Demographic': demographic,
        'Publisher': publisher
    }
    
    input_df = pd.DataFrame([input_dict])
    
    # Affichage
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📋 Caractéristiques du manga")
        
        # Tableau des caractéristiques
        display_df = input_df.T.rename(columns={0: 'Valeur'})
        st.dataframe(display_df, use_container_width=True)
    
    # Prédiction
    if st.sidebar.button("🚀 Prédire les ventes", type="primary", use_container_width=True):
        
        # Prédiction
        sales_pred = model.predict(input_df)[0]
        
        with col2:
            st.subheader("🎯 Ventes prédites")
            
            # Affichage avec style
            st.markdown(f"## {sales_pred:.1f} millions")
            
            # Comparaison avec des mangas célèbres
            st.markdown("### 📊 Comparaison avec des best-sellers")
            
            # Données de comparaison
            comparison_data = {
                'Manga': ['Votre manga', 'One Piece', 'Dragon Ball', 'Naruto', 'Demon Slayer'],
                'Ventes (millions)': [sales_pred, 516.6, 260, 250, 150]
            }
            comp_df = pd.DataFrame(comparison_data)
            
            # Graphique de comparaison
            fig = px.bar(comp_df, x='Manga', y='Ventes (millions)',
                         title="Comparaison avec les best-sellers",
                         color='Ventes (millions)',
                         color_continuous_scale='Viridis')
            
            # Mise en évidence de la prédiction
            fig.update_traces(marker_line_width=2,
                             marker_line_color="black",
                             selector=dict(name='Votre manga'))
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Interprétation
            st.markdown("### 📈 Analyse du potentiel")
            
            if sales_pred > 200:
                st.success("⭐ **Potentiel exceptionnel !** (Niveau One Piece)")
            elif sales_pred > 100:
                st.success("🌟 **Excellent potentiel de best-seller**")
            elif sales_pred > 50:
                st.info("📈 **Bon potentiel commercial**")
            elif sales_pred > 20:
                st.info("📊 **Potentiel modéré**")
            else:
                st.warning("📉 **Potentiel limité**")
            
            # Facteurs clés
            st.markdown("### 🔍 Facteurs influençant la prédiction")
            
            factors = []
            if volumes > 50:
                factors.append("✅ Nombre de volumes élevé (>50)")
            if publication_years > 10:
                factors.append("✅ Longue durée de publication (>10 ans)")
            if demographic == "Shōnen":
                factors.append("✅ Démographie Shōnen (la plus vendeuse)")
            if publisher == "Shueisha":
                factors.append("✅ Éditeur Shueisha (leader du marché)")
            if ongoing:
                factors.append("🔄 Série en cours (potentiel de ventes futures)")
            
            if factors:
                for factor in factors:
                    st.markdown(f"- {factor}")
            else:
                st.markdown("- Aucun facteur de succès majeur identifié")
    
    # Section d'analyse des données
    st.markdown("---")
    st.subheader("📊 Analyse du marché des mangas")
    
    if df_manga is not None:
        tab1, tab2, tab3 = st.tabs(["Top 10", "Par démographie", "Par éditeur"])
        
        with tab1:
            top10 = df_manga.nlargest(10, 'Approximate sales in million(s)')
            fig = px.bar(top10, x='Manga series', y='Approximate sales in million(s)',
                        title="Top 10 des mangas les plus vendus",
                        color='Approximate sales in million(s)',
                        color_continuous_scale='Viridis')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            demo_stats = df_manga.groupby('Demographic')['Approximate sales in million(s)'].agg(['mean', 'sum', 'count']).reset_index()
            fig = px.pie(demo_stats, values='sum', names='Demographic',
                        title="Part de marché par démographie",
                        hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            pub_stats = df_manga.groupby('Publisher')['Approximate sales in million(s)'].sum().nlargest(5).reset_index()
            fig = px.bar(pub_stats, x='Publisher', y='Approximate sales in million(s)',
                        title="Top 5 éditeurs par ventes totales",
                        color='Approximate sales in million(s)',
                        color_continuous_scale='Plasma')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Données de référence non disponibles")

else:
    st.warning("⚠️ Veuillez vérifier que le modèle est présent dans 'models/manga_model.pkl'")