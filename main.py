from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import json
from pathlib import Path
from typing import Optional

app = FastAPI(
    title="Scouts ML API",
    version="1.0.0",
    description="API de prédiction Scouts pour n8n"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_participants_model_sql.pkl"
FEATURES_PATH = BASE_DIR / "participants_features.json"

# Chargement sécurisé des fichiers
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"Fichier features introuvable : {FEATURES_PATH}")

model = joblib.load(MODEL_PATH)

with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    expected_features = json.load(f)


class ParticipantsInput(BaseModel):
    # Champs complets du modèle
    bk_activite_instance: Optional[str] = None
    date_complete: Optional[str] = None
    jour: Optional[int] = None
    nom_jour: Optional[str] = None
    mois: Optional[int] = None
    nom_mois: Optional[str] = None
    trimestre: Optional[int] = None
    annee: Optional[int] = None
    saison_scout: Optional[str] = None
    type_jour: Optional[str] = None
    code_unite: Optional[str] = None
    nom_unite: Optional[str] = None
    federation: Optional[str] = None
    region: Optional[str] = None
    ville: Optional[str] = None
    gouvernorat: Optional[str] = None
    effectif_unite: Optional[float] = None
    type_reference_unite: Optional[str] = None
    est_unite_interne: Optional[int] = None
    code_section: Optional[str] = None
    nom_section: Optional[str] = None
    tranche_age: Optional[str] = None
    code_activite: Optional[str] = None
    nom_activite: Optional[str] = None
    type_activite: Optional[str] = None
    categorie_activite: Optional[str] = None
    lieu: Optional[str] = None
    duree_prevue_heures: Optional[float] = None
    niveau_difficulte: Optional[str] = None
    source_origine: Optional[str] = None
    condition_meteo: Optional[str] = None
    temperature_min: Optional[float] = None
    temperature_max: Optional[float] = None
    temperature_moyenne: Optional[float] = None
    temperature_categorie: Optional[str] = None
    niveau_risque: Optional[str] = None
    precipitation: Optional[float] = None
    vent_fort: Optional[int] = None
    source_meteo: Optional[str] = None
    periode: Optional[str] = None
    code_source: Optional[str] = None
    type_source: Optional[str] = None
    nom_source: Optional[str] = None
    code_sponsor: Optional[str] = None
    nom_sponsor: Optional[str] = None
    type_sponsor: Optional[str] = None
    secteur_activite: Optional[str] = None
    niveau_partenariat: Optional[str] = None
    local_national: Optional[str] = None
    code_canal: Optional[str] = None
    plateforme: Optional[str] = None
    type_contenu: Optional[str] = None
    type_campagne: Optional[str] = None
    cible: Optional[str] = None
    sponsorise: Optional[int] = None
    code_accompagnateur: Optional[str] = None
    niveau_experience: Optional[str] = None
    certification: Optional[str] = None
    annees_experience: Optional[float] = None
    statut_formation: Optional[str] = None
    code_equipement: Optional[str] = None
    type_equipement: Optional[str] = None
    categorie_equipement: Optional[str] = None
    niveau_securite: Optional[str] = None
    obligatoire: Optional[int] = None
    nb_presences: Optional[float] = None
    capacite_max: Optional[float] = None
    nb_avis_total: Optional[float] = None
    nb_avis_positifs: Optional[float] = None
    nb_incidents_qualite: Optional[float] = None
    nb_incidents_securite: Optional[float] = None
    nb_accompagnateurs: Optional[float] = None
    cout_equipement: Optional[float] = None
    recettes_totales: Optional[float] = None
    nb_vues: Optional[float] = None
    nb_likes: Optional[float] = None
    nb_commentaires: Optional[float] = None
    nb_partages: Optional[float] = None
    nb_interactions: Optional[float] = None

    # Champs alias utiles pour n8n / tests rapides
    saison: Optional[str] = Field(default=None, description="Alias simple pour saison_scout")
    unite: Optional[str] = Field(default=None, description="Alias simple pour nom_unite")
    duree_jours: Optional[float] = Field(default=None, description="Alias simple pour duree_prevue_heures")
    budget_prevu: Optional[float] = Field(default=None, description="Alias possible pour recettes_totales")
    nb_equipements_prevus: Optional[float] = Field(default=None, description="Alias possible pour cout_equipement")

    class Config:
        extra = "ignore"


class ParticipantsResponse(BaseModel):
    status: str
    target: str
    prediction_nb_participants: float
    model_name: str
    used_features_count: int


@app.get("/")
def root():
    return {"message": "Scouts ML API running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "expected_features_count": len(expected_features),
        "model_name": MODEL_PATH.name,
    }


@app.post("/predict/participants", response_model=ParticipantsResponse)
def predict_participants(data: ParticipantsInput):
    try:
        input_dict = data.model_dump()

        # Mapping des alias simples vers les vraies colonnes du modèle
        if input_dict.get("saison") and not input_dict.get("saison_scout"):
            input_dict["saison_scout"] = input_dict["saison"]

        if input_dict.get("unite") and not input_dict.get("nom_unite"):
            input_dict["nom_unite"] = input_dict["unite"]

        if input_dict.get("duree_jours") is not None and not input_dict.get("duree_prevue_heures"):
            input_dict["duree_prevue_heures"] = input_dict["duree_jours"]

        if input_dict.get("budget_prevu") is not None and not input_dict.get("recettes_totales"):
            input_dict["recettes_totales"] = input_dict["budget_prevu"]

        if input_dict.get("nb_equipements_prevus") is not None and not input_dict.get("cout_equipement"):
            input_dict["cout_equipement"] = input_dict["nb_equipements_prevus"]

        # Construire une ligne avec exactement les features attendues
        row = {feature: input_dict.get(feature, None) for feature in expected_features}
        df = pd.DataFrame([row])

        prediction = model.predict(df)[0]

        return ParticipantsResponse(
            status="success",
            target="nb_participants",
            prediction_nb_participants=float(prediction),
            model_name=MODEL_PATH.name,
            used_features_count=len(expected_features),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")