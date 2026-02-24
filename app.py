# app.py - Page d'accueil avec navigation multi-pages
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import base64
from io import BytesIO

# pour utiliser notre fichier .css
with open('assets/style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Configuration de la page
# st.set_page_config(
#     page_title="ML Dashboard - Projet IA",
#     page_icon="🤖",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# CSS personnalisé pour un meilleur rendu
def local_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.3s;
        height: 100%;
    }
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .card-title {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 10px;
    }
    .card-desc {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 15px;
    }
    .metric-highlight {
        background-color: #e3f2fd;
        border-left: 4px solid #1E88E5;
        padding: 10px;
        margin: 10px 0;
        border-radius: 0 5px 5px 0;
    }
    </style>
    """, unsafe_allow_html=True)

local_css()

# En-tête
st.markdown('<p class="main-header">🤖 DASHBOARD DE MACHINE LEARNING</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Projet d\'Introduction à l\'Intelligence Artificielle - Licence 3 MTQ</p>', unsafe_allow_html=True)

# Barre latérale pour la navigation
st.sidebar.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=100)
st.sidebar.title("Navigation")
st.sidebar.markdown("---")

# Menu de navigation
page = st.sidebar.radio(
    "Choisissez une section :",
    ["Accueil", "📊 Partie 1 - Census (Classification)", 
     "🚗 Partie 2 - Auto-MPG (Régression)", 
     "📚 Partie 3 - Analyse Mangas"]
)

# Affichage conditionnel des pages
if page == "Accueil":
    # Affichage des cartes de présentation
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="card">
            <div class="card-title">📊 Partie 1</div>
            <div class="card-desc">Classification - Census</div>
            <p>Prédiction des classes de revenu (>50K vs ≤50K) à partir de données démographiques américaines.</p>
            <p><strong>Modèles :</strong> KNN, Arbres, Random Forest, Gradient Boosting</p>
            <p><strong>Meilleur modèle :</strong> Gradient Boosting (AUC = 0.892)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">🚗 Partie 2</div>
            <div class="card-desc">Régression - Auto-MPG</div>
            <p>Prédiction de la consommation de véhicules (mpg) à partir de leurs caractéristiques techniques.</p>
            <p><strong>Modèles :</strong> KNN Régression, Random Forest, Gradient Boosting</p>
            <p><strong>Meilleur modèle :</strong> Gradient Boosting (R² = 0.79)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="card">
            <div class="card-title">📚 Partie 3</div>
            <div class="card-desc">Analyse - Best-selling Mangas</div>
            <p>Prédiction des ventes de mangas à partir du nombre de volumes, de la durée, de la démographie, etc.</p>
            <p><strong>Dataset :</strong> 187 mangas best-sellers</p>
            <p><strong>Meilleur modèle :</strong> Gradient Boosting (R² = 0.78)</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Statistiques globales
    st.subheader("📈 Aperçu des datasets")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Census - Instances", "3 142 comtés")
    with col2:
        st.metric("Census - Variables", "38")
    with col3:
        st.metric("Auto-MPG - Instances", "398 véhicules")
    with col4:
        st.metric("Mangas - Instances", "187 séries")
    
    # Instructions d'utilisation
    with st.expander("ℹ️ Comment utiliser ce dashboard ?"):
        st.markdown("""
        **Navigation :**
        - Utilisez le menu dans la barre latérale pour accéder aux différentes parties
        - Chaque partie propose une interface interactive de prédiction
        
        **Pour la Partie 1 (Census) :**
        - Ajustez les caractéristiques du comté avec les sliders
        - Obtenez la prédiction de la classe de revenu et la probabilité associée
        
        **Pour la Partie 2 (Auto-MPG) :**
        - Saisissez les caractéristiques du véhicule
        - Obtenez la consommation prédite en mpg et en L/100km
        
        **Pour la Partie 3 (Mangas) :**
        - Entrez les caractéristiques d'un manga hypothétique
        - Estimez ses ventes potentielles et comparez aux best-sellers
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("*Projet réalisé dans le cadre du cours d'Introduction à l'IA - Licence 3 Management des Techniques Quantitatives*")

else:
    # Redirection vers les pages correspondantes
    if page == "📊 Partie 1 - Census (Classification)":
        st.switch_page("pages/1_census.py")
    elif page == "🚗 Partie 2 - Auto-MPG (Régression)":
        st.switch_page("pages/2_autompg.py")
    elif page == "📚 Partie 3 - Analyse Mangas":
        st.switch_page("pages/3_manga.py")