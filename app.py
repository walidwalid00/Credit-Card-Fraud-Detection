import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from sklearn.metrics import confusion_matrix, classification_report, f1_score

# --- 1. Charger et préparer les données ---
@st.cache_data
def load_and_preprocess_data():
    data = pd.read_csv('creditcard.csv')

    # Séparer les features (X) et la cible (y)
    X = data.drop('Class', axis=1)
    y = data['Class']

    # Normalisation des colonnes 'Amount' et 'Time'
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    X['Time'] = scaler.fit_transform(X[['Time']])

    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Application de SMOTE uniquement sur l'ensemble d'entraînement
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    return X_train_smote, X_test, y_train_smote, y_test, X.columns

X_train_smote, X_test, y_train_smote, y_test, feature_names = load_and_preprocess_data()

# --- 2. Entraîner le modèle (ici une régression logistique) ---
@st.cache_resource
def train_model(X_train, y_train):
    model = LogisticRegression(solver='liblinear', random_state=42, n_jobs=-1) # n_jobs=-1 utilise tous les cœurs
    model.fit(X_train, y_train)
    return model

model = train_model(X_train_smote, y_train_smote)

# --- 3. Interface Streamlit ---
st.set_page_config(page_title="Détection de Fraude par Carte Bancaire", layout="wide")

st.title("💳 Détection de Fraude par Carte Bancaire")
st.markdown("Ce démonstrateur utilise un modèle de Machine Learning pour prédire si une transaction est frauduleuse ou non.")

st.sidebar.header("Paramètres de la Transaction")
st.sidebar.markdown("Ajustez les valeurs pour simuler une nouvelle transaction.")

# Sliders pour les features V1 à V28 (utilisez des valeurs min/max du dataset)
# Nous allons simplifier un peu car il y a 28 features + Time + Amount
# Pour une démo, on peut montrer quelques-unes des plus "importantes" ou toutes si on veut être exhaustif.
# Pour l'exemple, prenons une sélection et laissons le reste à 0 ou à la moyenne.

# Création d'un dictionnaire pour stocker les inputs
input_features = {}

st.subheader("Variables Anonymisées (V1-V28)")
col1, col2, col3, col4 = st.columns(4) # Diviser en 4 colonnes pour une meilleure lisibilité

# Exemple de sélection de quelques variables V importantes
# En pratique, il faudrait idéalement iterer sur toutes ou permettre à l'utilisateur d'en choisir.
# Pour cette démo, je vais générer des sliders pour V1 à V5 et V10 à V15 par exemple, pour ne pas surcharger.

for i in range(1, 29): # V1 à V28
    col = eval(f"col{(i-1)%4 + 1}") # Alterner entre les colonnes
    if f'V{i}' in feature_names: # S'assurer que la feature existe
        # Utiliser les min/max observés dans les données réelles pour les sliders
        min_val = X_train_smote[f'V{i}'].min()
        max_val = X_train_smote[f'V{i}'].max()
        mean_val = X_train_smote[f'V{i}'].mean()

        input_features[f'V{i}'] = col.slider(f'V{i}', float(min_val), float(max_val), float(mean_val), key=f'slider_V{i}')
    else:
        input_features[f'V{i}'] = 0.0 # Valeur par défaut si la feature n'est pas dans le dataset (ne devrait pas arriver ici)

st.subheader("Montant et Temps de la Transaction")
col_time, col_amount = st.columns(2)
input_features['Time'] = col_time.slider('Temps écoulé depuis la première transaction (sec)', 0.0, X_train_smote['Time'].max(), X_train_smote['Time'].mean())
input_features['Amount'] = col_amount.slider('Montant de la Transaction', 0.0, X_train_smote['Amount'].max(), X_train_smote['Amount'].mean())


# Reconstruire le DataFrame pour la prédiction
# Assurez-vous que l'ordre des colonnes est le même que celui utilisé pour l'entraînement
input_df = pd.DataFrame([input_features], columns=feature_names)

# --- 4. Faire la prédiction ---
st.markdown("---")
if st.button("Prédire si c'est une fraude"):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    st.subheader("Résultat de la Prédiction :")
    if prediction[0] == 0:
        st.success(f"✅ Transaction Légitime (Probabilité de non-fraude : {prediction_proba[0][0]*100:.2f}%)")
        st.balloons()
    else:
        st.error(f"🚨 FRAUDE DÉTECTÉE ! (Probabilité de fraude : {prediction_proba[0][1]*100:.2f}%)")
        st.snow()

    st.markdown("### Évaluation du Modèle (sur l'ensemble de test)")
    y_pred = model.predict(X_test)
    st.write("F1-Score :", f1_score(y_test, y_pred, average='weighted'))
    st.text("Rapport de Classification :\n" + classification_report(y_test, y_pred))

    # Afficher la matrice de confusion
    st.write("### Matrice de Confusion")
    cm = confusion_matrix(y_test, y_pred)
    st.write(pd.DataFrame(cm, index=["Réel: Non Fraude", "Réel: Fraude"], columns=["Prédit: Non Fraude", "Prédit: Fraude"]))

    st.warning("Note : La performance ici est basée sur l'ensemble de test, non sur la transaction simulée.")