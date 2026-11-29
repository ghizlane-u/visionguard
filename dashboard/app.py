import streamlit as st
import pandas as pd, json, sqlite3
from pathlib import Path
from backend.config import DB_PATH

st.set_page_config(page_title="VisionGuard AI",page_icon="🔎",layout="wide")
st.title("VisionGuard AI — Contrôle qualité intelligent")
st.caption("Dashboard local des inspections enregistrées par l'API FastAPI.")

if not DB_PATH.exists():
    st.info("Aucune base de données pour le moment. Démarrez l'API et envoyez une première inspection.")
    st.stop()
con=sqlite3.connect(DB_PATH)
df=pd.read_sql_query("SELECT * FROM inspections ORDER BY id DESC",con)
con.close()
if df.empty:
    st.info("Aucune inspection enregistrée.")
    st.stop()

c1,c2,c3=st.columns(3)
c1.metric("Total inspections",len(df))
c2.metric("PatchCore",int((df.model=="patchcore").sum()))
c3.metric("YOLO",int((df.model=="yolo").sum()))
st.subheader("Répartition par modèle")
st.bar_chart(df.model.value_counts())
st.subheader("Historique")
st.dataframe(df[["id","created_at","model","filename","status","score"]],use_container_width=True)
st.subheader("Détail d'une inspection")
selected=st.selectbox("Choisir une inspection",df.id.tolist())
row=df[df.id==selected].iloc[0]
st.write({"Modèle":row.model,"Fichier":row.filename,"Statut":row.status,"Score":row.score})
try:
    result=json.loads(row.result_json)
    st.json(result)
    if row.image_path and Path(row.image_path).exists():
        st.image(row.image_path,caption="Image envoyée",width=500)
    if row.result_image_path and Path(row.result_image_path).exists():
        st.image(row.result_image_path,caption="Résultat / heatmap",width=500)
except Exception as e:
    st.warning(f"Impossible d'afficher le détail : {e}")
