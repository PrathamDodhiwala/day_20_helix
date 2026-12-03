"""HELIX — Explainable AI & Model Decision Lab. Synthetic data; no external API."""
import io
import json
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="HELIX | Decision Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif;color:#EDF1FF}
.stApp{background:radial-gradient(ellipse at 85% -10%,rgba(108,75,208,.15),transparent 38%),#090D18}
.block-container{max-width:1540px;padding-top:1.45rem;padding-bottom:4rem}
[data-testid="stSidebar"]{background:#0D1323;border-right:1px solid #263047}
[data-testid="stSidebar"] .block-container{padding-top:1.4rem}
[data-testid="stSidebar"] *{color:#EAF0FF!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{border:1px solid transparent;border-radius:10px;padding:9px 12px;margin-bottom:5px;background:#141D30}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#30284C;border-color:#8269CC}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-weight:650!important}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]>label>div:first-child{display:none}
.stMarkdown h1,.stMarkdown h2,.stMarkdown h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.035em}
.stMarkdown h2{font-size:1.3rem;margin:0 0 .8rem}
.stMarkdown p{line-height:1.55}
[data-testid="stMetric"]{background:#11192A;border:1px solid #27314B;border-radius:14px;padding:16px 18px}
[data-testid="stMetricLabel"]{color:#99A8C5}
[data-testid="stMetricValue"]{color:#F5F6FF;font-family:'Space Grotesk',sans-serif}
[data-testid="stVerticalBlockBorderWrapper"]>div{border-color:#27314B!important;background:#101827!important;border-radius:16px!important}
[data-testid="stFileUploader"],.stTextInput>div>div,.stNumberInput>div>div,.stSelectbox>div>div{background:#151F33!important;color:#F2F5FF!important;border-color:#34415F!important}
input,textarea,[data-baseweb="select"] *{color:#F2F5FF!important}
[data-baseweb="popover"] *{color:#EAF0FF!important}
[data-baseweb="popover"]{background:#151F33!important}
.stButton button[kind="primary"],.stDownloadButton button{background:#876AF0!important;border:0!important;color:white!important;border-radius:10px!important;font-weight:700}
.stButton button{border-radius:10px!important}
[data-testid="stAlert"]{background:#1B2740!important;color:#F2F5FF!important;border:1px solid #384C70}
[data-testid="stAlert"] *{color:#F2F5FF!important}
[data-testid="stDataFrame"]{border:1px solid #26314B;border-radius:12px;overflow:hidden}
.helix-eyebrow{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:#A999F7;font-weight:800}
.helix-hero{background:linear-gradient(105deg,#171D35 0%,#171B32 60%,#252044 100%);border:1px solid #33365D;border-radius:22px;padding:29px 32px;margin-bottom:22px;position:relative;overflow:hidden}
.helix-hero:after{content:'◈';position:absolute;right:38px;top:-65px;font-size:240px;color:rgba(166,138,255,.07);font-family:serif}
.helix-hero h1{font:700 39px 'Space Grotesk',sans-serif;letter-spacing:-.055em;margin:10px 0 5px;color:#F6F4FF}
.helix-hero p{color:#ADB9D1;font-size:14px;margin:0}
.helix-pill{display:inline-block;border:1px solid #5C518F;background:#2A2545;color:#CBBEFF;padding:6px 11px;border-radius:50px;font-size:11px;font-weight:800;letter-spacing:.07em}
.helix-panel{background:#11192A;border:1px solid #2B3550;border-radius:16px;padding:20px 22px;margin-bottom:15px}
.helix-panel h3{font:700 17px 'Space Grotesk',sans-serif;margin:5px 0 8px;color:#F0F2FF}
.helix-panel p{color:#AAB8D1;margin:0;font-size:13px}
.helix-number{font:700 42px 'Space Grotesk',sans-serif;color:#EDEBFF;letter-spacing:-.05em;margin:7px 0}
.helix-kicker{color:#9AAAC9;font-size:11px;text-transform:uppercase;letter-spacing:.15em;font-weight:800}
.helix-tag{color:#B5FFDF;background:#173B36;padding:6px 10px;border-radius:8px;font-size:12px;font-weight:800;display:inline-block}
.helix-footer{font-size:12px;color:#8795B3;margin-top:25px}
</style>""",unsafe_allow_html=True)

COLORS={"violet":"#A58BFF","cyan":"#65D8E6","mint":"#6FE0B3","amber":"#F8BC74","muted":"#9DACC7"}
FEATURES=["Engagement","Session depth","Task completion","Response latency","Feature adoption","Support friction","Consistency","Recent activity"]
@st.cache_data(show_spinner=False)
def get_data(seed=42):
    X,y=make_classification(n_samples=1800,n_features=8,n_informative=6,n_redundant=1,n_clusters_per_class=2,weights=[.54,.46],class_sep=1.05,flip_y=.035,random_state=seed)
    X=pd.DataFrame(X,columns=FEATURES)
    return X,pd.Series(y,name="Outcome")
@st.cache_resource(show_spinner=False)
def get_model(seed=42):
    X,y=get_data(seed)
    a,b,c,d=train_test_split(X,y,test_size=.27,stratify=y,random_state=seed)
    model=RandomForestClassifier(n_estimators=160,max_depth=9,min_samples_leaf=3,random_state=seed,n_jobs=-1)
    model.fit(a,c)
    pred=model.predict(b)
    proba=model.predict_proba(b)[:,1]
    importance=permutation_importance(model,b,d,n_repeats=5,random_state=seed,n_jobs=1,scoring="accuracy")
    return model,a,b,c,d,pred,proba,importance

def chart_layout(fig,height=340):
    fig.update_layout(template="plotly_dark",paper_bgcolor="#11192A",plot_bgcolor="#11192A",font=dict(family="DM Sans",color="#BAC6DC",size=12),height=height,margin=dict(l=18,r=20,t=24,b=24),legend=dict(orientation="h",y=1.14,x=0),hoverlabel=dict(bgcolor="#222D48",font_color="#FFF"))
    fig.update_xaxes(gridcolor="#253149",zerolinecolor="#253149",linecolor="#34415C")
    fig.update_yaxes(gridcolor="#253149",zerolinecolor="#253149",linecolor="#34415C")
    return fig

def panel(title,description=""):
    st.markdown(f'<div class="helix-panel"><h3>{html.escape(title)}</h3><p>{html.escape(description)}</p></div>',unsafe_allow_html=True)

def header(kicker,title,subtitle):
    st.markdown(f'<div class="helix-hero"><span class="helix-pill">{html.escape(kicker)}</span><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div style="font:800 29px Space Grotesk;color:#EAE6FF;letter-spacing:-.07em">◈ HELIX<span style="color:#A58BFF">.</span></div><div class="helix-eyebrow" style="margin:4px 0 28px">DECISION INTELLIGENCE / 020</div>',unsafe_allow_html=True)
    page=st.radio("WORKSPACES",["◈  Intelligence Overview","◎  Prediction Playground","▥  Explainability Studio","◫  Model Diagnostics","↧  Data & Export"],label_visibility="visible")
    st.markdown("---")
    st.markdown('<div class="helix-kicker">MODEL STATUS</div><div style="margin:10px 0"><span class="helix-tag">● READY · RANDOM FOREST</span></div><p style="font-size:12px;color:#9EAEC8">Synthetic dataset · 1,800 records<br>Fixed train/test split · Seed 42</p>',unsafe_allow_html=True)

X,y=get_data(); model,Xtrain,Xtest,ytrain,ytest,pred,proba,perm=get_model()
acc=accuracy_score(ytest,pred); bal=balanced_accuracy_score(ytest,pred); auc=roc_auc_score(ytest,proba)
importance=pd.DataFrame({"Feature":FEATURES,"Importance":perm.importances_mean,"Std":perm.importances_std}).sort_values("Importance",ascending=True)

if "Overview" in page:
    header("MODEL / EXPERIMENT 020","Explain every decision.","A focused workspace for understanding predictions, model reliability and feature influence.")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("TEST ACCURACY",f"{acc:.1%}")
    c2.metric("BALANCED ACCURACY",f"{bal:.1%}")
    c3.metric("ROC–AUC",f"{auc:.3f}")
    c4.metric("EVALUATION SAMPLES",f"{len(ytest):,}")
    st.write("")
    left,right=st.columns([1.55,1],gap="large")
    with left:
        st.subheader("01 / Feature influence")
        fig=go.Figure(go.Bar(x=importance.Importance,y=importance.Feature,orientation="h",marker=dict(color=importance.Importance,colorscale=[[0,"#51477C"],[1,"#A58BFF"]]),hovertemplate="%{y}<br>Mean accuracy change: %{x:.4f}<extra></extra>"))
        fig.update_layout(xaxis_title="Mean accuracy decrease after shuffling")
        st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    with right:
        st.subheader("02 / Prediction mix")
        counts=pd.Series(pred).value_counts().reindex([0,1],fill_value=0)
        fig=go.Figure(go.Pie(labels=["Class 0","Class 1"],values=counts.values,hole=.72,marker=dict(colors=["#5D6B8F","#A58BFF"]),textinfo="percent",sort=False))
        fig.add_annotation(text=f"{len(pred)}<br><span style='font-size:12px'>predictions</span>",x=.5,y=.5,showarrow=False,font=dict(size=24,color="#F1EEFF"))
        st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    panel("Interpretation note","Permutation importance is a model-level sensitivity measure. It does not establish causal effects or explain a single prediction.")

elif "Playground" in page:
    header("INTERACTIVE / WHAT-IF","Prediction playground.","Modify an input profile, run the model, and inspect how its estimated probability responds.")
    base=Xtest.iloc[0].copy()
    if "profile" not in st.session_state:
        st.session_state.profile={k:float(base[k]) for k in FEATURES}
    controls,result=st.columns([1.15,1],gap="large")
    with controls:
        st.subheader("01 / Configure the signal")
        with st.container(border=True):
            for i in range(0,len(FEATURES),2):
                cols=st.columns(2)
                for j,col in enumerate(cols):
                    key=FEATURES[i+j]
                    lo=float(X[key].quantile(.01)); hi=float(X[key].quantile(.99))
                    with col:
                        st.session_state.profile[key]=st.slider(key,min_value=round(lo,2),max_value=round(hi,2),value=float(np.clip(st.session_state.profile[key],lo,hi)),step=.01,key=f"slider_{i+j}")
    with result:
        st.subheader("02 / Live model output")
        row=pd.DataFrame([st.session_state.profile])[FEATURES]
        prob=float(model.predict_proba(row)[0,1]); baseline=float(model.predict_proba(pd.DataFrame([base])[FEATURES])[0,1])
        st.markdown(f'<div class="helix-panel"><div class="helix-kicker">CLASS 1 PROBABILITY</div><div class="helix-number">{prob:.1%}</div><span class="helix-tag">PREDICTED CLASS {int(prob>=.5)}</span><p style="margin-top:13px">Difference from initial sample: {prob-baseline:+.1%} points</p></div>',unsafe_allow_html=True)
        fig=go.Figure(go.Indicator(mode="gauge+number",value=prob*100,number={"suffix":"%","font":{"size":35,"color":"#EDEBFF"}},gauge={"axis":{"range":[0,100],"tickcolor":"#91A0BF"},"bar":{"color":"#A58BFF"},"bgcolor":"#17213A","borderwidth":0,"steps":[{"range":[0,50],"color":"#243049"},{"range":[50,100],"color":"#30264C"}],"threshold":{"line":{"color":"#65D8E6","width":3},"thickness":.75,"value":50}}))
        st.plotly_chart(chart_layout(fig,260),use_container_width=True)
        panel("What this means","Changing one feature can alter the prediction, but this is a model what-if experiment—not a causal explanation or SHAP attribution.")
        st.download_button("Export current prediction",data=pd.DataFrame([{**st.session_state.profile,"probability_class_1":prob,"predicted_class":int(prob>=.5)}]).to_csv(index=False),file_name="helix_prediction.csv",mime="text/csv",use_container_width=True)

elif "Explainability" in page:
    header("INTERPRET / GLOBAL","Explainability studio.","Inspect which inputs the trained model relies on and explore model response curves.")
    st.subheader("01 / Global permutation importance")
    fig=go.Figure(go.Bar(x=importance.Importance,y=importance.Feature,orientation="h",marker_color="#A58BFF",error_x=dict(type="data",array=importance.Std,color="#65D8E6")))
    st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    st.subheader("02 / Model response explorer")
    chosen=st.selectbox("Feature to vary",FEATURES)
    reference=Xtest.median().to_frame().T
    grid=np.linspace(float(X[chosen].quantile(.01)),float(X[chosen].quantile(.99)),70)
    samples=pd.concat([reference]*len(grid),ignore_index=True)
    samples[chosen]=grid
    probs=model.predict_proba(samples[FEATURES])[:,1]
    fig=go.Figure(go.Scatter(x=grid,y=probs,mode="lines",line=dict(color="#65D8E6",width=3),fill="tozeroy",fillcolor="rgba(101,216,230,.09)"))
    fig.update_layout(xaxis_title=chosen,yaxis_title="Class 1 probability",yaxis_range=[0,1])
    st.plotly_chart(chart_layout(fig,310),use_container_width=True)
    panel("Interpretation guardrail","The response curve varies one feature while fixing others at median values. These combinations may be uncommon in the training data. It is not a causal effect estimate.")

elif "Diagnostics" in page:
    header("VALIDATE / HELD-OUT","Model diagnostics.","Review generalisation metrics on a stratified test split, with confusion matrix and ROC curve.")
    a,b,c=st.columns(3); a.metric("Accuracy",f"{acc:.2%}"); b.metric("Balanced accuracy",f"{bal:.2%}"); c.metric("ROC–AUC",f"{auc:.3f}")
    left,right=st.columns(2,gap="large")
    with left:
        st.subheader("Confusion matrix")
        cm=confusion_matrix(ytest,pred,labels=[0,1])
        fig=go.Figure(go.Heatmap(z=cm,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],colorscale=[[0,"#1D2741"],[1,"#A58BFF"]],showscale=False,text=cm,texttemplate="%{text}",textfont={"size":24,"color":"white"}))
        st.plotly_chart(chart_layout(fig,350),use_container_width=True)
    with right:
        st.subheader("ROC curve")
        fpr,tpr,_=roc_curve(ytest,proba)
        fig=go.Figure();fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name="Model",line=dict(color="#65D8E6",width=3)));fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Chance",line=dict(color="#7C87A3",dash="dash")))
        fig.update_layout(xaxis_title="False positive rate",yaxis_title="True positive rate")
        st.plotly_chart(chart_layout(fig,350),use_container_width=True)
    st.subheader("Classification report")
    st.dataframe(pd.DataFrame(classification_report(ytest,pred,output_dict=True)).T.round(3),use_container_width=True)

else:
    header("DATA / EXPORT","Dataset & exports.","Inspect the reproducible synthetic dataset and download predictions, importance scores or model metrics.")
    st.info("The built-in dataset is generated with scikit-learn and contains no real people or operational records.")
    st.subheader("Dataset preview")
    full=X.copy();full["Outcome"]=y
    st.dataframe(full.head(100),use_container_width=True,height=320)
    a,b,c=st.columns(3)
    a.download_button("Download synthetic dataset",full.to_csv(index=False),"helix_synthetic_dataset.csv","text/csv",use_container_width=True)
    output=Xtest.copy();output["actual"]=ytest;output["predicted"]=pred;output["probability_class_1"]=proba
    b.download_button("Download test predictions",output.to_csv(index=False),"helix_test_predictions.csv","text/csv",use_container_width=True)
    c.download_button("Download feature importance",importance.to_csv(index=False),"helix_feature_importance.csv","text/csv",use_container_width=True)
    metrics={"accuracy":float(acc),"balanced_accuracy":float(bal),"roc_auc":float(auc),"test_samples":len(ytest),"dataset":"synthetic","model":"RandomForestClassifier","seed":42}
    st.download_button("Download metrics JSON",json.dumps(metrics,indent=2),"helix_metrics.json","application/json")

st.markdown('<div class="helix-footer">HELIX / DAY 20 · SYNTHETIC DATA · EXPLAINABLE MACHINE LEARNING RESEARCH WORKSPACE · NOT FOR PRODUCTION DECISIONS</div>',unsafe_allow_html=True)
