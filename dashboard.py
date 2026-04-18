# ================================================================
#  NETFLIX RECOMMENDATION SYSTEM — DASHBOARD  (Section 2.9)
#
#  HOW TO RUN:
#    streamlit run dashboard.py
#    Opens at http://localhost:8501
#
#  Place netflix_dataset.csv in the same folder.
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Netflix Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
h1, h2, h3 { color: #E50914; }
.kpi { background:#1a1a1a; border:1px solid #333; border-radius:10px;
       padding:16px; text-align:center; margin-bottom:8px; }
.kpi .val { font-size:1.8rem; font-weight:800; color:#E50914; }
.kpi .lbl { font-size:0.78rem; color:#aaa; margin-top:4px; }
.reco-card { background:#1a1a1a; border:1px solid #333; border-radius:10px;
             padding:14px 18px; margin-bottom:10px; }
.reco-card .rank { font-size:1.4rem; font-weight:800; color:#E50914; }
.reco-card .title { font-size:1.1rem; font-weight:700; color:#fff; }
.reco-card .meta  { font-size:0.82rem; color:#aaa; margin-top:4px; }
.reco-card .bar-bg { background:#333; border-radius:4px; height:10px; margin-top:8px; }
.reco-card .bar-fill { background:linear-gradient(90deg,#E50914,#ff6b6b);
                        border-radius:4px; height:10px; }
.stTabs [data-baseweb="tab"] { color:#ccc; font-weight:600; }
.stTabs [aria-selected="true"] { color:#E50914; border-bottom:2px solid #E50914; }
</style>
""", unsafe_allow_html=True)


# ── Load & preprocess ────────────────────────────────────────
@st.cache_data
def load_and_prepare():
    df = pd.read_csv("netflix_dataset.csv")

    # Standardise gender
    df["gender"] = df["gender"].map(
        {"M":"Male","F":"Female","Male":"Male","Female":"Female","Other":"Other"}
    ).fillna("Other")

    # Standardise other messy categoricals
    df["subscription_type"] = df["subscription_type"].str.strip().str.lower().replace(
        {"free trial":"basic","premium":"premium","standard":"standard","basic":"basic"}
    )
    df["device"] = df["device"].str.strip().str.title().replace(
        {"Smart Tv":"Smart TV","Mobile":"Mobile","Gaming Console":"Gaming Console"}
    )

    df = df.ffill().bfill()
    df["completion_percentage"] = df["completion_percentage"].clip(0, 100)

    # Drop PII
    pii = [c for c in ["user_name","email","phone_number","session_id"] if c in df.columns]
    df = df.drop(columns=pii)

    return df

@st.cache_data
def build_model(df_raw):
    df = df_raw.copy()

    binary_cols = ["is_kids_profile","continue_watching","added_to_list","shared_account"]
    for c in binary_cols:
        if c in df.columns:
            df[c] = df[c].map({"Yes":1,"No":0,True:1,False:0,
                                "TRUE":1,"FALSE":0,"1":1,"0":0}).fillna(0).astype(int)

    le = LabelEncoder()
    cat_cols = ["gender","country","subscription_type","content_type","genre",
                "age_rating","device","time_of_day","audio_language","subtitle_language",
                "profile_name","content_title","content_id"]
    for c in cat_cols:
        if c in df.columns and df[c].dtype == "object":
            df[c] = le.fit_transform(df[c].astype(str))

    date_cols = ["account_created_date","watch_date","last_login"]
    df = df.drop(columns=[c for c in date_cols if c in df.columns])

    target    = "completion_percentage"
    feat_cols = [c for c in df.columns if c != target
                 and df[c].dtype in [np.float64, np.int64, int, float]]
    X = df[feat_cols].fillna(0)
    y = df[target].fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    models = {
        "Linear Regression" : LinearRegression(),
        "Random Forest"     : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting" : GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    results = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        yp = mdl.predict(X_test)
        results[name] = dict(model=mdl, y_pred=yp,
            MAE=mean_absolute_error(y_test, yp),
            RMSE=np.sqrt(mean_squared_error(y_test, yp)),
            R2=r2_score(y_test, yp))

    best_name = max(results, key=lambda k: results[k]["R2"])
    best_mdl  = results[best_name]["model"]

    return best_mdl, best_name, results, feat_cols, X_train, df, X_test, y_test

@st.cache_data
def get_content_meta(df_raw):
    # Single-valued genre per title (mode)
    meta = (df_raw.groupby("content_title")
                  .agg(genre=("genre", lambda x: x.mode()[0]),
                       content_type=("content_type", lambda x: x.mode()[0]),
                       avg_completion=("completion_percentage","mean"),
                       avg_rating=("rating","mean"))
                  .reset_index())
    return meta


try:
    df_raw = load_and_prepare()
except FileNotFoundError:
    st.error("❌  **netflix_dataset.csv not found.** Place it in the same folder as dashboard.py.")
    st.stop()

with st.spinner("Training models…"):
    best_mdl, best_name, all_results, feat_cols, X_train, df_enc, X_test, y_test = build_model(df_raw)

content_meta = get_content_meta(df_raw)
all_titles   = sorted(df_raw["content_title"].dropna().unique().tolist())


# ── Helper: dark axes ─────────────────────────────────────────
def dark(ax, fig):
    ax.set_facecolor("#111"); fig.patch.set_facecolor("#111")
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#444")
    ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
    if ax.title: ax.title.set_color("white")


# ── Predict completion for a user × title combination ─────────
def predict_for_user(user_inputs: dict, title: str) -> float:
    # Build a feature row using training-set medians as base
    row = pd.DataFrame([X_train.median()], columns=feat_cols)

    # Override with user-provided values (already numeric from sliders/selects)
    for k, v in user_inputs.items():
        if k in feat_cols:
            row[k] = v

    # Content-level features: use mean of that title's rows in encoded dataset
    title_rows = df_enc[df_enc.index.isin(
        df_raw[df_raw["content_title"] == title].index
    )]
    if len(title_rows) > 0:
        for c in feat_cols:
            if c not in user_inputs and c in title_rows.columns:
                row[c] = title_rows[c].mean()

    pred = float(np.clip(best_mdl.predict(row)[0], 0, 100))
    return pred


# ═══════════════════════════════════════════════════════════════
#  SIDEBAR FILTERS (for EDA tabs)
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎬 Netflix DS Dashboard")
    st.markdown("---")
    st.markdown("### EDA Filters")
    sel_sub = st.selectbox("Subscription Type",
                           ["All"] + sorted(df_raw["subscription_type"].dropna().unique()))
    sel_dev = st.selectbox("Device",
                           ["All"] + sorted(df_raw["device"].dropna().unique()))
    sel_gen = st.selectbox("Gender", ["All","Male","Female","Other"])
    age_range = st.slider("Age Range",
                          int(df_raw["age"].min()), int(df_raw["age"].max()),
                          (int(df_raw["age"].min()), int(df_raw["age"].max())))
    st.markdown("---")
    st.caption("23CS63C Data Science · EL Report · Section 2.9")

mask = ((df_raw["age"] >= age_range[0]) & (df_raw["age"] <= age_range[1]))
if sel_sub != "All": mask &= df_raw["subscription_type"] == sel_sub
if sel_dev != "All": mask &= df_raw["device"]            == sel_dev
if sel_gen != "All": mask &= df_raw["gender"]            == sel_gen
df_f = df_raw[mask].copy()


# ═══════════════════════════════════════════════════════════════
#  TITLE
# ═══════════════════════════════════════════════════════════════
st.title("🎬 Netflix Recommendation System")
st.markdown(f"**{len(df_f):,}** records shown · filtered from **{len(df_raw):,}** total")
st.divider()

# KPIs
k1,k2,k3,k4,k5,k6 = st.columns(6)
for col, lbl, val in [
    (k1,"Total Records",      f"{len(df_f):,}"),
    (k2,"Avg Completion %",   f"{df_f['completion_percentage'].mean():.1f}%"),
    (k3,"Avg Rating",         f"{df_f['rating'].mean():.2f}/5"),
    (k4,"Avg Watch Time",     f"{df_f['watch_time_minutes'].mean():.0f} min"),
    (k5,"Avg Bandwidth",      f"{df_f['bandwidth_mbps'].mean():.1f} Mbps"),
    (k6,"Unique Titles",      f"{df_f['content_title'].nunique()}"),
]:
    col.markdown(f'<div class="kpi"><div class="val">{val}</div>'
                 f'<div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.divider()

# ═══════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════
tab_reco, tab_eda, tab_stats, tab_ml, tab_pca, tab_data = st.tabs([
    "🎯 Get Recommendations",
    "📊 EDA & Visualisations",
    "📈 Statistics",
    "🤖 ML Models",
    "🔬 PCA & Tests",
    "📋 Data Explorer",
])


# ═══════════════════════════════════════════════════════════════
#  TAB 1 — GET RECOMMENDATIONS  (the main feature)
# ═══════════════════════════════════════════════════════════════
with tab_reco:
    st.header("🎯 Personalised Movie Recommendations")
    st.markdown("Fill in your profile below. The model will predict your completion % "
                "for every title and recommend the top matches.")
    st.divider()

    # ── User Input Form ───────────────────────────────────────
    with st.form("user_form"):
        st.subheader("👤 Your Profile")

        c1, c2, c3 = st.columns(3)
        with c1:
            u_age    = st.slider("Age", 13, 77, 25)
            u_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            u_sub    = st.selectbox("Subscription Type",
                                    sorted(df_raw["subscription_type"].dropna().unique()))
        with c2:
            u_device = st.selectbox("Device",
                                    sorted(df_raw["device"].dropna().unique()))
            u_tod    = st.selectbox("Time of Day",
                                    ["Morning","Afternoon","Evening","Night","Late Night"])
            u_bw     = st.slider("Bandwidth (Mbps)", 5, 55, 25)
        with c3:
            u_rating  = st.slider("Rating you usually give", 0.0, 5.0, 3.5, step=0.5)
            u_buf     = st.slider("Avg Buffering Events", 0, 20, 2)
            u_kids    = st.selectbox("Kids Profile?", ["No", "Yes"])
            u_shared  = st.selectbox("Shared Account?", ["No", "Yes"])

        st.divider()
        st.subheader("🎬 Preferred Genre (optional filter)")
        genre_filter = st.multiselect(
            "Show only these genres (leave empty for all)",
            options=sorted(df_raw["genre"][~df_raw["genre"].str.contains(",", na=False)]
                           .dropna().unique()),
            default=[]
        )
        top_n = st.slider("How many recommendations?", 3, 22, 10)

        submitted = st.form_submit_button("🔮 Get My Recommendations", use_container_width=True)

    # ── Run recommendations ────────────────────────────────────
    if submitted:
        # Encode user inputs to numbers
        def encode_val(col, val):
            """Encode a single categorical value the same way the model was trained."""
            col_series = df_raw[col].dropna().astype(str)
            le_tmp     = LabelEncoder()
            le_tmp.fit(col_series)
            try:
                return int(le_tmp.transform([str(val)])[0])
            except Exception:
                return 0

        user_inputs = {
            "age"             : u_age,
            "rating"          : u_rating,
            "bandwidth_mbps"  : u_bw,
            "buffering_count" : u_buf,
            "is_kids_profile" : 1 if u_kids == "Yes" else 0,
            "shared_account"  : 1 if u_shared == "Yes" else 0,
            "gender"          : encode_val("gender",            u_gender),
            "subscription_type": encode_val("subscription_type", u_sub),
            "device"          : encode_val("device",            u_device),
            "time_of_day"     : encode_val("time_of_day",       u_tod),
        }

        # Score all titles
        scores = []
        for title in all_titles:
            meta_row = content_meta[content_meta["content_title"] == title]
            if meta_row.empty:
                continue
            genre_val = meta_row["genre"].values[0]
            ctype_val = meta_row["content_type"].values[0]
            avg_comp  = meta_row["avg_completion"].values[0]
            avg_rat   = meta_row["avg_rating"].values[0]

            pred = predict_for_user(user_inputs, title)
            scores.append({
                "Title"               : title,
                "Genre"               : genre_val,
                "Type"                : ctype_val,
                "Predicted Completion": pred,
                "Avg Rating"          : round(avg_rat, 1),
                "Avg Completion"      : round(avg_comp, 1),
            })

        df_reco = pd.DataFrame(scores).sort_values(
            "Predicted Completion", ascending=False).reset_index(drop=True)

        # Apply genre filter if selected
        if genre_filter:
            df_reco = df_reco[df_reco["Genre"].isin(genre_filter)]

        df_reco = df_reco.head(top_n)

        if df_reco.empty:
            st.warning("No titles match that genre filter. Try removing the filter.")
        else:
            st.success(f"✅ Top {len(df_reco)} recommendations for your profile "
                       f"(Age {u_age}, {u_gender}, {u_sub}, {u_device})")
            st.divider()

            # ── Recommendation cards ──────────────────────────────
            MEDALS = {1:"🥇", 2:"🥈", 3:"🥉"}
            for i, row in df_reco.iterrows():
                rank       = i + 1
                pct        = row["Predicted Completion"]
                bar_width  = int(pct)
                medal      = MEDALS.get(rank, f"#{rank}")

                st.markdown(f"""
                <div class="reco-card">
                  <span class="rank">{medal}</span>
                  <span class="title" style="margin-left:10px">{row["Title"]}</span>
                  <div class="meta">
                    Genre: <b>{row["Genre"]}</b> &nbsp;|&nbsp;
                    Type: <b>{row["Type"]}</b> &nbsp;|&nbsp;
                    Avg Rating: <b>{row["Avg Rating"]}/5</b> &nbsp;|&nbsp;
                    Global Avg Completion: <b>{row["Avg Completion"]}%</b>
                  </div>
                  <div style="display:flex; align-items:center; margin-top:10px; gap:10px;">
                    <div style="flex:1">
                      <div class="bar-bg">
                        <div class="bar-fill" style="width:{bar_width}%"></div>
                      </div>
                    </div>
                    <span style="color:#E50914; font-weight:800; font-size:1.05rem; min-width:50px">
                      {pct:.1f}%
                    </span>
                  </div>
                  <div style="color:#888; font-size:0.75rem; margin-top:4px;">
                    Predicted completion % for your profile
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

            # ── Bar chart ─────────────────────────────────────────
            st.subheader("Recommendation Chart")
            fig, ax = plt.subplots(figsize=(10, max(4, len(df_reco)*0.55)))
            bar_c   = plt.cm.Reds(np.linspace(0.35, 0.9, len(df_reco)))[::-1]
            titles  = df_reco["Title"].tolist()[::-1]
            vals    = df_reco["Predicted Completion"].tolist()[::-1]
            bars    = ax.barh(titles, vals, color=bar_c)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                        f"{v:.1f}%", va="center", fontsize=9, fontweight="bold",
                        color="white")
            ax.set_xlabel("Predicted Completion %", color="white")
            ax.set_xlim(0, 115)
            ax.set_title(f"Top {len(df_reco)} Recommendations — Predicted Completion %",
                         fontsize=12, fontweight="bold", color="white")
            dark(ax, fig)
            st.pyplot(fig, use_container_width=True)

            # ── Table ─────────────────────────────────────────────
            st.subheader("Full Results Table")
            df_display = df_reco.copy()
            df_display.index = df_display.index + 1
            df_display["Predicted Completion"] = df_display["Predicted Completion"].map(
                lambda x: f"{x:.1f}%")
            st.dataframe(df_display, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 2 — EDA
# ═══════════════════════════════════════════════════════════════
with tab_eda:
    st.header("EDA & Visualisations")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Completion % Distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(df_f["completion_percentage"], bins=30, kde=True, color="#E50914", ax=ax)
        dark(ax, fig); st.pyplot(fig, use_container_width=True)

    with c2:
        st.subheader("Gender Distribution")
        fig, ax  = plt.subplots(figsize=(6, 3.5))
        gcounts  = df_f["gender"].value_counts()
        gcols    = ["#E50914" if g=="Male" else "#221f1f" if g=="Female" else "#b20710"
                    for g in gcounts.index]
        bars = ax.bar(gcounts.index, gcounts.values, color=gcols)
        for bar, v in zip(bars, gcounts.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10,
                    f"{v:,}", ha="center", color="white", fontsize=9, fontweight="bold")
        ax.set_ylim(0, gcounts.max()*1.15)
        dark(ax, fig); st.pyplot(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Subscription Split")
        fig, ax = plt.subplots(figsize=(5, 4.5))
        sub = df_f["subscription_type"].value_counts()
        ax.pie(sub.values, labels=sub.index, autopct="%1.1f%%", startangle=140,
               colors=["#E50914","#b20710","#ff6b6b","#221f1f"])
        fig.patch.set_facecolor("#111")
        for t in ax.texts: t.set_color("white")
        st.pyplot(fig, use_container_width=True)

    with c4:
        st.subheader("Completion % by Subscription Type")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(data=df_f, x="subscription_type", y="completion_percentage",
                    palette="Reds", hue="subscription_type", legend=False, ax=ax)
        plt.xticks(rotation=15, ha="right")
        dark(ax, fig); st.pyplot(fig, use_container_width=True)

    st.subheader("Top 15 Genre Distribution")
    df_sg = df_f[~df_f["genre"].str.contains(",", na=False)]
    top15 = df_sg["genre"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(12, 5))
    bar_c   = plt.cm.Reds(np.linspace(0.35, 0.9, 15))[::-1]
    ax.barh(top15.index[::-1], top15.values[::-1], color=bar_c)
    for i, v in enumerate(top15.values[::-1]):
        ax.text(v+0.5, i, str(v), va="center", fontsize=9, color="white")
    ax.set_xlabel("Count", color="white"); ax.set_ylabel("Genre", color="white")
    ax.set_xlim(0, top15.max()*1.12)
    dark(ax, fig); st.pyplot(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.subheader("Watch Time vs Completion %")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df_f["watch_time_minutes"], df_f["completion_percentage"],
                   alpha=0.25, s=8, color="#E50914")
        ax.set_xlabel("Watch Time (min)", color="white")
        ax.set_ylabel("Completion %", color="white")
        dark(ax, fig); st.pyplot(fig, use_container_width=True)

    with c6:
        st.subheader("Completion % by Content Type")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_f, x="content_type", y="completion_percentage",
                    palette="Reds", hue="content_type", legend=False, ax=ax)
        plt.xticks(rotation=15, ha="right")
        dark(ax, fig); st.pyplot(fig, use_container_width=True)

    st.subheader("Device Usage Heatmap by Month")
    df_f2 = df_f.copy()
    df_f2["watch_month"] = pd.to_datetime(
        pd.read_csv("netflix_dataset.csv").loc[df_f.index, "watch_date"],
        errors="coerce").dt.month
    heat = df_f2.groupby(["device","watch_month"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(13, 4))
    sns.heatmap(heat, cmap="Reds", linewidths=0.3, annot=True, fmt="d", ax=ax)
    ax.set_facecolor("#111"); fig.patch.set_facecolor("#111")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
    st.pyplot(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 3 — STATISTICS
# ═══════════════════════════════════════════════════════════════
with tab_stats:
    st.header("Descriptive Statistics & Dispersion")
    num_cols = [c for c in ["completion_percentage","watch_time_minutes","rating",
                             "bandwidth_mbps","buffering_count","age","duration_minutes"]
                if c in df_f.columns]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Descriptive Statistics")
        st.dataframe(df_f[num_cols].describe().round(3), use_container_width=True)
    with c2:
        st.subheader("Dispersion Metrics")
        rows = [{"Column":c, "Mean":round(df_f[c].mean(),3),
                 "Median":round(df_f[c].median(),3),
                 "Std Dev":round(df_f[c].std(),3),
                 "Variance":round(df_f[c].var(),3),
                 "Range":round(df_f[c].max()-df_f[c].min(),2)}
                for c in num_cols]
        st.dataframe(pd.DataFrame(rows).set_index("Column"), use_container_width=True)

    st.subheader("Watch Time by Time of Day")
    fig, ax = plt.subplots(figsize=(12, 4))
    tod_order = df_f["time_of_day"].value_counts().index
    sns.boxplot(data=df_f, x="time_of_day", y="watch_time_minutes",
                order=tod_order, palette="Reds", hue="time_of_day", legend=False, ax=ax)
    dark(ax, fig); st.pyplot(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 4 — ML MODELS
# ═══════════════════════════════════════════════════════════════
with tab_ml:
    st.header("ML Models — Predict Completion %")
    st.success(f"Best Model: **{best_name}**  (R² = {all_results[best_name]['R2']:.4f})")

    mrows = [{"Model":n,"MAE":round(r["MAE"],4),"RMSE":round(r["RMSE"],4),"R²":round(r["R2"],4)}
             for n, r in all_results.items()]
    st.dataframe(pd.DataFrame(mrows).set_index("Model"), use_container_width=True)

    best_r = all_results[best_name]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, best_r["y_pred"], alpha=0.35, color="#E50914", s=10)
        ax.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()],"w--",lw=1.5)
        ax.set_xlabel("Actual %",color="white"); ax.set_ylabel("Predicted %",color="white")
        dark(ax,fig); st.pyplot(fig, use_container_width=True)

    with c2:
        st.subheader("Residual Plot")
        resids = y_test - best_r["y_pred"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(best_r["y_pred"], resids, alpha=0.35, color="#b20710", s=10)
        ax.axhline(0, color="white", lw=1.3, ls="--")
        ax.set_xlabel("Predicted %",color="white"); ax.set_ylabel("Residuals",color="white")
        dark(ax,fig); st.pyplot(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("R² Comparison")
        names_l = list(all_results.keys())
        r2s     = [all_results[n]["R2"] for n in names_l]
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.barh(names_l, r2s, color=["#E50914","#b20710","#ff6b6b"])
        for bar, v in zip(bars, r2s):
            ax.text(v+0.002, bar.get_y()+bar.get_height()/2,
                    f"{v:.4f}", va="center", color="white", fontsize=9)
        dark(ax,fig); st.pyplot(fig, use_container_width=True)

    with c4:
        st.subheader("Top 10 Feature Importances")
        rf_m = all_results["Random Forest"]["model"]
        imp  = pd.Series(rf_m.feature_importances_, index=feat_cols)
        top10 = imp.sort_values(ascending=False).head(10).sort_values()
        fig, ax = plt.subplots(figsize=(5, 4))
        top10.plot(kind="barh", color="#E50914", ax=ax)
        ax.set_xlabel("Score", color="white")
        dark(ax,fig); st.pyplot(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 5 — PCA & TESTS
# ═══════════════════════════════════════════════════════════════
with tab_pca:
    st.header("PCA & Hypothesis Testing")
    from scipy import stats as sci_stats

    pca_feats = [c for c in ["age","rating","watch_time_minutes","completion_percentage",
                              "bandwidth_mbps","buffering_count","duration_minutes"]
                 if c in df_enc.columns]
    X_pca = StandardScaler().fit_transform(df_enc[pca_feats].fillna(0))
    pca2  = PCA(n_components=2)
    pr    = pca2.fit_transform(X_pca)
    pca_f = PCA().fit(X_pca)
    ev    = pca_f.explained_variance_ratio_*100
    cumev = np.cumsum(ev)

    c1, c2 = st.columns([3,1])
    with c1:
        st.subheader("PCA Scatter — PC1 vs PC2")
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(pr[:,0], pr[:,1], c=df_enc["subscription_type"].values,
                        cmap="Reds", alpha=0.4, s=12)
        plt.colorbar(sc, ax=ax, label="Subscription Type (encoded)")
        ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)", color="white")
        ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)", color="white")
        dark(ax, fig); st.pyplot(fig, use_container_width=True)
    with c2:
        st.metric("PC1 Variance", f"{pca2.explained_variance_ratio_[0]*100:.2f}%")
        st.metric("PC2 Variance", f"{pca2.explained_variance_ratio_[1]*100:.2f}%")
        st.metric("Combined",     f"{sum(pca2.explained_variance_ratio_)*100:.2f}%")

    st.subheader("Scree Plot")
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.bar(range(1, len(ev)+1), ev, color="#E50914", alpha=0.8)
    ax1.set_xlabel("Principal Component", color="white")
    ax1.set_ylabel("Individual Variance (%)", color="#E50914")
    ax2 = ax1.twinx()
    ax2.plot(range(1, len(cumev)+1), cumev, "b-o", lw=2, ms=5)
    ax2.axhline(80, color="lime", ls="--", lw=1.2)
    ax2.set_ylabel("Cumulative Variance (%)", color="#4dc3ff")
    ax2.set_ylim(0, 105)
    ax2.tick_params(colors="white")
    dark(ax1, fig); ax1.set_facecolor("#111"); fig.patch.set_facecolor("#111")
    st.pyplot(fig, use_container_width=True)

    st.divider()
    st.subheader("Hypothesis Tests")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### T-Test: Premium vs Basic Completion %")
        prem = df_raw[df_raw["subscription_type"]=="premium"]["completion_percentage"].dropna()
        basi = df_raw[df_raw["subscription_type"]=="basic"]["completion_percentage"].dropna()
        t_s, t_p = sci_stats.ttest_ind(prem, basi, equal_var=False)
        st.metric("t-statistic", f"{t_s:.4f}")
        st.metric("p-value",     f"{t_p:.4f}")
        if t_p < 0.05: st.success("Significant difference (p < 0.05)")
        else:          st.warning("No significant difference")
    with c4:
        st.markdown("#### Z-Test: Mean Completion % vs 50%")
        z_s = (df_raw["completion_percentage"].mean()-50) / \
              (df_raw["completion_percentage"].std()/np.sqrt(len(df_raw)))
        z_p = 2*(1-sci_stats.norm.cdf(abs(z_s)))
        st.metric("z-statistic", f"{z_s:.4f}")
        st.metric("p-value",     f"{z_p:.4f}")
        if z_p < 0.05: st.success("Mean differs significantly from 50%")
        else:          st.info("No significant difference from 50%")


# ═══════════════════════════════════════════════════════════════
#  TAB 6 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════
with tab_data:
    st.header("Data Explorer")
    st.markdown(f"Filtered: **{len(df_f):,}** rows × **{len(df_f.columns)}** columns")
    sel_cols = st.multiselect("Select columns",
                              df_f.columns.tolist(),
                              default=["age","gender","subscription_type","device",
                                       "genre","content_title","completion_percentage",
                                       "rating","watch_time_minutes"])
    st.dataframe(df_f[sel_cols if sel_cols else df_f.columns].head(200),
                 use_container_width=True)
    st.download_button("⬇️ Download Filtered CSV",
                       df_f.to_csv(index=False).encode("utf-8"),
                       "netflix_filtered.csv", "text/csv")

st.divider()
st.markdown('<p style="text-align:center;color:#555;font-size:0.8rem;">'
            'Netflix Recommendation System · 23CS63C Data Science · Section 2.9</p>',
            unsafe_allow_html=True)