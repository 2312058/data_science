# ================================================================
#  NETFLIX RECOMMENDATION SYSTEM — COMPLETE ANALYSIS
#  Covers ALL report sections 2.1 to 2.8
#
#  HOW TO RUN:
#    pip install pandas numpy matplotlib seaborn scikit-learn scipy
#    python netflix_analysis.py
#    All outputs saved to ./outputs/
# ================================================================

import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)
sns.set_theme(style='whitegrid')

def save(filename):
    plt.tight_layout()
    path = f'outputs/{filename}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  [SAVED] {path}')

def banner(num, title):
    print(f'\n{"="*65}\n  SECTION {num} -- {title}\n{"="*65}')

# ================================================================
#  SECTION 2.1 -- DATA COLLECTION
# ================================================================
banner('2.1', 'DATA COLLECTION')

df = pd.read_csv('netflix_dataset.csv')

print(f'\nDataset Name   : Netflix Viewing Behavior Dataset')
print(f'Source         : netflix_dataset.csv  (CSV / Tabular / Structured)')
print(f'Total Records  : {df.shape[0]:,} rows')
print(f'Total Features : {df.shape[1]} columns')
print(f'Memory Usage   : {df.memory_usage(deep=True).sum()/1024:.1f} KB')
print(f'Target Variable: completion_percentage (continuous regression)\n')

print('-- Attribute Descriptions --')
attribute_info = {
    'user_id'              : 'Unique user identifier | Numerical',
    'user_name'            : 'Name of user (PII dropped) | Categorical',
    'age'                  : 'Age of user in years | Numerical',
    'gender'               : 'Gender: Male / Female / Other | Categorical',
    'country'              : 'Country of the user | Categorical',
    'subscription_type'    : 'Plan: basic / standard / premium | Categorical',
    'account_created_date' : 'Account creation date | Date',
    'content_id'           : 'Unique content identifier | Categorical',
    'content_title'        : 'Title of movie/show watched | Categorical',
    'content_type'         : 'Movie / Series / Limited Series | Categorical',
    'genre'                : 'Genre (Action, Comedy, Drama...) | Categorical',
    'duration_minutes'     : 'Total content duration in minutes | Numerical',
    'release_year'         : 'Year content was released | Numerical',
    'age_rating'           : 'Content certification (TV-PG, TV-MA...) | Categorical',
    'watch_date'           : 'Date of viewing session | Date',
    'watch_time_minutes'   : 'Minutes user actually watched | Numerical',
    'completion_percentage': '% of content completed -- TARGET | Numerical',
    'rating'               : 'User rating given 1-5 | Numerical',
    'device'               : 'Device: Mobile / Desktop / Smart TV | Categorical',
    'time_of_day'          : 'Viewing slot: Morning / Evening / Night | Categorical',
    'session_id'           : 'Session identifier (dropped) | Categorical',
    'bandwidth_mbps'       : 'Internet bandwidth in Mbps | Numerical',
    'buffering_count'      : 'Number of buffering events | Numerical',
    'audio_language'       : 'Audio track language | Categorical',
    'subtitle_language'    : 'Subtitle language | Categorical',
    'profile_name'         : 'Netflix profile name used | Categorical',
    'is_kids_profile'      : 'Kids profile? (Yes/No) | Binary',
    'continue_watching'    : 'Resumed from previous session? | Binary',
    'added_to_list'        : 'Added to My List? | Binary',
    'shared_account'       : 'Shared account? | Binary',
    'last_login'           : 'Date of most recent login | Date',
    'email'                : 'User email (PII dropped) | Categorical',
    'phone_number'         : 'User phone (PII dropped) | Categorical',
}
for col, desc in attribute_info.items():
    print(f'  {col:<25} : {desc}')

fig, ax = plt.subplots(figsize=(8, 4))
type_counts = df.dtypes.astype(str).value_counts()
ax.bar(type_counts.index, type_counts.values, color=['#E50914', '#221f1f', '#b20710'])
ax.set_title('Column Data Types in Dataset', fontsize=13, fontweight='bold')
ax.set_xlabel('Data Type'); ax.set_ylabel('Number of Columns')
for i, v in enumerate(type_counts.values):
    ax.text(i, v + 0.1, str(v), ha='center', fontweight='bold')
save('fig2_1_dataset_info')

# ================================================================
#  SECTION 2.2 -- PRE-PROCESSING
# ================================================================
banner('2.2', 'PRE-PROCESSING')

# Step 0: Standardise gender values FIRST (fixes M/F/Male duplicates)
print('\n-- Step 0: Standardise Gender Values --')
gender_map = {'M': 'Male', 'F': 'Female', 'Male': 'Male',
              'Female': 'Female', 'Other': 'Other'}
df['gender'] = df['gender'].map(gender_map).fillna('Other')
print(f'  Gender after standardisation: {df["gender"].value_counts().to_dict()}')

# Step 1: Missing values
print('\n-- Step 1: Missing Values --')
missing     = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
has_miss    = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
has_miss    = has_miss[has_miss['Missing Count'] > 0]
print(has_miss if not has_miss.empty else '  No missing values found.')
print(f'  Total columns with missing values: {len(has_miss)}')

fig, ax = plt.subplots(figsize=(12, 4))
if has_miss.empty:
    ax.bar(['No Missing Values'], [0], color='#55A868')
else:
    has_miss['Missing %'].sort_values(ascending=False).plot(kind='bar', ax=ax, color='#E50914')
ax.set_title('Missing Values per Column', fontsize=13, fontweight='bold')
ax.set_xlabel('Column'); ax.set_ylabel('Missing %')
plt.xticks(rotation=45, ha='right')
save('fig2_2a_missing_values')

# Step 2: Handle missing
print('\n-- Step 2: Handle Missing Values --')
df = df.ffill().bfill()
num_cols_raw = df.select_dtypes(include=np.number).columns
df[num_cols_raw] = df[num_cols_raw].fillna(df[num_cols_raw].mean())
for c in df.select_dtypes(include='object').columns:
    df[c] = df[c].fillna(df[c].mode()[0])
print(f'  Remaining missing: {df.isnull().sum().sum()}')

# Step 3: Remove duplicates
print('\n-- Step 3: Remove Duplicates --')
before = len(df)
print(f'  Duplicates found: {df.duplicated().sum()}')
df = df.drop_duplicates()
print(f'  Rows before: {before} | After: {len(df)} | Removed: {before - len(df)}')

# Step 4: Fix inconsistencies
print('\n-- Step 4: Fix Inconsistent Values --')
for col in ['account_created_date', 'watch_date', 'last_login']:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')
df['completion_percentage'] = df['completion_percentage'].clip(0, 100)
pii = [c for c in ['user_name', 'email', 'phone_number', 'session_id'] if c in df.columns]
df = df.drop(columns=pii)
print(f'  Dropped PII: {pii}')

# Step 5: Encode
print('\n-- Step 5: Encode Categorical Variables --')
df_viz = df.copy()   # keep string labels for all visualisation charts

binary_cols = ['is_kids_profile', 'continue_watching', 'added_to_list', 'shared_account']
for c in binary_cols:
    if c in df.columns:
        df[c] = df[c].map({'Yes': 1, 'No': 0, True: 1, False: 0,
                           'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0}).fillna(0).astype(int)
        print(f'  {c}: Yes/No -> 1/0')

le = LabelEncoder()
cat_encode = ['gender', 'country', 'subscription_type', 'content_type', 'genre',
              'age_rating', 'device', 'time_of_day', 'audio_language',
              'subtitle_language', 'profile_name', 'content_title', 'content_id']
for c in cat_encode:
    if c in df.columns and df[c].dtype == 'object':
        df[c] = le.fit_transform(df[c].astype(str))
        print(f'  {c}: LabelEncoded -> {df[c].nunique()} classes')

date_cols = ['account_created_date', 'watch_date', 'last_login']
df     = df.drop(columns=[c for c in date_cols if c in df.columns])
df_viz = df_viz.drop(columns=[c for c in date_cols if c in df_viz.columns])
print(f'\n  Final shape after encoding: {df.shape}')

# Correlation heatmap
top_feats = [c for c in ['completion_percentage', 'watch_time_minutes', 'rating',
                          'bandwidth_mbps', 'buffering_count', 'age',
                          'duration_minutes', 'release_year'] if c in df.columns]
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[top_feats].corr()
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)),
            annot=True, fmt='.2f', cmap='RdYlGn', linewidths=0.5,
            ax=ax, vmin=-1, vmax=1)
ax.set_title('Correlation Heatmap (Key Numeric Features)', fontsize=13, fontweight='bold')
save('fig2_2b_correlation_heatmap')

# ================================================================
#  SECTION 2.3 -- STANDARDISATION
# ================================================================
banner('2.3', 'STANDARDISATION')

target     = 'completion_percentage'
feat_cols  = [c for c in df.columns if c != target
              and df[c].dtype in [np.float64, np.int64]]
scale_demo = [c for c in ['age', 'watch_time_minutes', 'bandwidth_mbps',
                            'duration_minutes', 'rating'] if c in df.columns]
print(f'  Features scaled: {len(feat_cols)}')

fig, axes = plt.subplots(1, len(scale_demo), figsize=(14, 4))
for ax, col in zip(axes, scale_demo):
    ax.hist(df[col].dropna(), bins=25, color='#E50914', edgecolor='white', alpha=0.8)
    ax.set_title(col, fontsize=9); ax.set_xlabel('Original Value')
fig.suptitle('Before Standardisation', fontsize=13, fontweight='bold')
save('fig2_3a_before_scaling')

mm   = MinMaxScaler()
df_mm = pd.DataFrame(mm.fit_transform(df[feat_cols]), columns=feat_cols)
print('\n  Min-Max (0-1) sample:')
print(df_mm[scale_demo].head(3).round(4).to_string())

zs   = StandardScaler()
df_zs = pd.DataFrame(zs.fit_transform(df[feat_cols]), columns=feat_cols)
print('\n  Z-Score (mean=0, std=1) sample:')
print(df_zs[scale_demo].head(3).round(4).to_string())

fig, axes = plt.subplots(1, len(scale_demo), figsize=(14, 4))
for ax, col in zip(axes, scale_demo):
    ax.hist(df_zs[col].dropna(), bins=25, color='#221f1f', edgecolor='white', alpha=0.9)
    ax.set_title(col, fontsize=9); ax.set_xlabel('Z-Score')
fig.suptitle('After Z-Score Standardisation', fontsize=13, fontweight='bold')
save('fig2_3b_after_scaling')

# ================================================================
#  SECTION 2.4 -- PCA
# ================================================================
banner('2.4', 'PRINCIPAL COMPONENT ANALYSIS')

pca_feats = [c for c in ['age', 'rating', 'watch_time_minutes', 'completion_percentage',
                          'bandwidth_mbps', 'buffering_count', 'duration_minutes']
             if c in df.columns]
X_pca     = StandardScaler().fit_transform(df[pca_feats].fillna(0))

pca_full  = PCA()
pca_full.fit(X_pca)
ev    = pca_full.explained_variance_ratio_ * 100
cumev = np.cumsum(ev)
for i, (e, ce) in enumerate(zip(ev, cumev)):
    print(f'  PC{i+1}: {e:.2f}%  (Cumulative: {ce:.2f}%)')

fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.bar(range(1, len(ev)+1), ev, color='#E50914', alpha=0.8, label='Individual')
ax1.set_xlabel('Principal Component')
ax1.set_ylabel('Explained Variance (%)', color='#E50914')
ax2 = ax1.twinx()
ax2.plot(range(1, len(cumev)+1), cumev, 'b-o', lw=2, ms=5, label='Cumulative')
ax2.axhline(80, color='green', ls='--', lw=1, label='80% line')
ax2.set_ylabel('Cumulative Variance (%)', color='blue')
ax2.set_ylim(0, 105)
l1, n1 = ax1.get_legend_handles_labels()
l2, n2 = ax2.get_legend_handles_labels()
ax1.legend(l1+l2, n1+n2, loc='center right')
ax1.set_title('Scree Plot -- Explained Variance per Principal Component',
              fontsize=13, fontweight='bold')
save('fig2_4b_scree_plot')

pca2       = PCA(n_components=2)
pca_result = pca2.fit_transform(X_pca)
print(f'\n  PC1: {pca2.explained_variance_ratio_[0]*100:.2f}%  '
      f'PC2: {pca2.explained_variance_ratio_[1]*100:.2f}%  '
      f'Combined: {sum(pca2.explained_variance_ratio_)*100:.2f}%')
pd.DataFrame({'PC1': pca_result[:,0], 'PC2': pca_result[:,1]}).to_csv(
    'outputs/pca_output.csv', index=False)

fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(pca_result[:,0], pca_result[:,1],
                c=df['subscription_type'].values, cmap='RdYlGn', alpha=0.5, s=15)
plt.colorbar(sc, ax=ax, label='Subscription Type (encoded)')
ax.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% variance)')
ax.set_title('PCA Scatter -- PC1 vs PC2 (coloured by Subscription Type)',
             fontsize=13, fontweight='bold')
save('fig2_4a_pca_scatter')

# ================================================================
#  SECTION 2.5 -- MODEL BUILDING
# ================================================================
banner('2.5', 'MODEL BUILDING')

X = df[feat_cols].fillna(0)
y = df[target].fillna(0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f'\n  Train: {X_train.shape[0]} records (70%)  |  Test: {X_test.shape[0]} records (30%)')

models = {
    'Linear Regression'  : LinearRegression(),
    'Random Forest'      : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting'  : GradientBoostingRegressor(n_estimators=100, random_state=42),
}
results = {}
for name, mdl in models.items():
    mdl.fit(X_train, y_train)
    yp = mdl.predict(X_test)
    results[name] = dict(model=mdl, y_pred=yp,
        MAE=mean_absolute_error(y_test, yp),
        MSE=mean_squared_error(y_test, yp),
        RMSE=np.sqrt(mean_squared_error(y_test, yp)),
        R2=r2_score(y_test, yp))
    r = results[name]
    print(f'\n  -- {name} --')
    print(f'     MAE={r["MAE"]:.4f}  MSE={r["MSE"]:.4f}  RMSE={r["RMSE"]:.4f}  R2={r["R2"]:.4f}')

best_name = max(results, key=lambda k: results[k]['R2'])
best      = results[best_name]
print(f'\n  Best Model: {best_name}  (R2={best["R2"]:.4f})')

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
colors    = ['#E50914', '#221f1f', '#b20710']
for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2']):
    vals = [results[n][metric] for n in results]
    bars = ax.bar(list(results.keys()), vals, color=colors)
    ax.set_title(metric, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([n.replace(' ', '\n') for n in results], fontsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)
fig.suptitle('Model Comparison -- MAE / RMSE / R2', fontsize=13, fontweight='bold')
save('fig2_5_model_comparison')

# ================================================================
#  SECTION 2.6 -- EVALUATING RESULTS
# ================================================================
banner('2.6', 'EVALUATING RESULTS')

print(f'  Best model: {best_name}  R2={best["R2"]:.4f}  MAE={best["MAE"]:.4f}  RMSE={best["RMSE"]:.4f}')

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(y_test, best['y_pred'], alpha=0.35, color='#E50914', s=12, label='Predictions')
mn, mx = y_test.min(), y_test.max()
ax.plot([mn, mx], [mn, mx], 'k--', lw=1.8, label='Perfect fit')
ax.set_xlabel('Actual Completion %'); ax.set_ylabel('Predicted Completion %')
ax.set_title(f'Actual vs Predicted Completion % ({best_name})', fontsize=13, fontweight='bold')
ax.legend()
save('fig2_6a_actual_vs_predicted')

residuals = y_test - best['y_pred']
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(best['y_pred'], residuals, alpha=0.35, color='#b20710', s=12)
ax.axhline(0, color='black', lw=1.5, ls='--')
ax.set_xlabel('Predicted Completion %'); ax.set_ylabel('Residuals')
ax.set_title(f'Residual Plot -- {best_name}', fontsize=13, fontweight='bold')
save('fig2_6b_residual_plot')

rf_model   = results['Random Forest']['model']
importance = pd.Series(rf_model.feature_importances_, index=feat_cols)
top10_feat = importance.sort_values(ascending=False).head(10).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
top10_feat.plot(kind='barh', color='#E50914', ax=ax)
ax.set_xlabel('Importance Score')
ax.set_title('Top 10 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
save('fig2_6c_feature_importance')

# Hypothesis tests
print('\n-- Hypothesis Tests --')
grps = df_viz['subscription_type'].unique()
if len(grps) >= 2:
    g1 = df_viz[df_viz['subscription_type']==grps[0]]['completion_percentage'].dropna()
    g2 = df_viz[df_viz['subscription_type']==grps[1]]['completion_percentage'].dropna()
    t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=False)
    print(f'  T-Test ({grps[0]} vs {grps[1]}): t={t_stat:.4f}  p={t_p:.4f}  '
          f'-> {"Significant (p<0.05)" if t_p<0.05 else "Not significant"}')

z_stat = (df[target].mean() - 50) / (df[target].std() / np.sqrt(len(df)))
z_p    = 2 * (1 - stats.norm.cdf(abs(z_stat)))
print(f'  Z-Test (mean vs 50%): z={z_stat:.4f}  p={z_p:.4f}  '
      f'-> {"Differs significantly" if z_p<0.05 else "No significant difference"}')

# ================================================================
#  SECTION 2.7 -- PREDICTION WITH MOVIE RECOMMENDATIONS
# ================================================================
banner('2.7', 'PREDICTION & MOVIE RECOMMENDATIONS')

# Sample user input
sample = pd.DataFrame([X_train.median()], columns=feat_cols)
if 'age'             in feat_cols: sample['age']             = 28
if 'rating'          in feat_cols: sample['rating']          = 4
if 'bandwidth_mbps'  in feat_cols: sample['bandwidth_mbps']  = 25
if 'buffering_count' in feat_cols: sample['buffering_count'] = 1

pred_val = float(np.clip(best['model'].predict(sample)[0], 0, 100))
print(f'\n  Sample User: age=28, rating=4, bandwidth=25Mbps, buffering=1')
print(f'  Predicted Completion % = {pred_val:.2f}%')

# Content-based recommendation: score every unique title
print('\n  Scoring all content titles...')
df_raw2 = pd.read_csv('netflix_dataset.csv')
# Fix gender in raw data too
df_raw2['gender'] = df_raw2['gender'].map(
    {'M':'Male','F':'Female','Male':'Male','Female':'Female','Other':'Other'}).fillna('Other')
df_raw2 = df_raw2.ffill().bfill()
df_raw2['completion_percentage'] = df_raw2['completion_percentage'].clip(0, 100)
pii3 = [c for c in ['user_name','email','phone_number','session_id'] if c in df_raw2.columns]
df_raw2 = df_raw2.drop(columns=pii3)

# Encode
for c in ['is_kids_profile','continue_watching','added_to_list','shared_account']:
    if c in df_raw2.columns:
        df_raw2[c] = df_raw2[c].map({'Yes':1,'No':0,True:1,False:0,
                                      'TRUE':1,'FALSE':0,'1':1,'0':0}).fillna(0).astype(int)
le3 = LabelEncoder()
for c in cat_encode:
    if c in df_raw2.columns and df_raw2[c].dtype == 'object':
        df_raw2[c] = le3.fit_transform(df_raw2[c].astype(str))
for d in ['account_created_date','watch_date','last_login']:
    if d in df_raw2.columns:
        df_raw2 = df_raw2.drop(columns=[d])

# Keep original title names aligned
titles_orig = pd.read_csv('netflix_dataset.csv')['content_title'].values[:len(df_raw2)]
df_raw2['_title_orig'] = titles_orig

# Average features per unique title, then override user-specific fields with sample user values
records = []
for title, grp in df_raw2.groupby('_title_orig'):
    row = grp[feat_cols].mean()
    for col in ['age','rating','bandwidth_mbps','buffering_count']:
        if col in feat_cols:
            row[col] = sample[col].values[0]
    row['_title'] = title
    records.append(row)

df_score          = pd.DataFrame(records)
titles_list       = df_score['_title'].values
X_score           = df_score[feat_cols].fillna(0)
pred_scores       = np.clip(best['model'].predict(X_score), 0, 100)

meta = (pd.read_csv('netflix_dataset.csv')
          [['content_title','genre','content_type']]
          .drop_duplicates('content_title'))
reco = (pd.DataFrame({'content_title': titles_list, 'predicted_completion': pred_scores})
          .merge(meta, on='content_title', how='left')
          .sort_values('predicted_completion', ascending=False)
          .reset_index(drop=True))

print('\n' + '='*65)
print('  TOP 10 RECOMMENDED CONTENT FOR THIS USER PROFILE')
print('  (Ranked by Predicted Completion %)')
print('='*65)
print(f'  {"#":<4} {"Title":<35} {"Genre":<20} {"Type":<18} {"Pred %"}')
print('  ' + '-'*85)
for i, row in reco.head(10).iterrows():
    print(f'  {i+1:<4} {str(row["content_title"]):<35} '
          f'{str(row["genre"])[:18]:<20} '
          f'{str(row["content_type"])[:16]:<18} '
          f'{row["predicted_completion"]:.1f}%')
print('='*65)

# Recommendation bar chart
top10r = reco.head(10)
fig, ax = plt.subplots(figsize=(10, 5))
bar_colors = plt.cm.Reds(np.linspace(0.35, 0.9, 10))[::-1]
bars = ax.barh(top10r['content_title'][::-1],
               top10r['predicted_completion'][::-1], color=bar_colors)
for bar, val in zip(bars, top10r['predicted_completion'][::-1]):
    ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Predicted Completion %')
ax.set_xlim(0, 110)
ax.set_title('Top 10 Content Recommendations\n(Predicted Completion % for Sample User)',
             fontsize=13, fontweight='bold')
save('fig2_7_recommendations')

# ================================================================
#  SECTION 2.8 -- VISUALIZATION (10 charts, clean titles only)
# ================================================================
banner('2.8', 'VISUALIZATION (10 Charts)')

# V1: Completion % Distribution
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(df_viz['completion_percentage'], bins=30, kde=True, color='#E50914', ax=ax)
ax.set_title('Completion % Distribution', fontsize=13, fontweight='bold')
ax.set_xlabel('Completion Percentage'); ax.set_ylabel('Count')
save('fig2_8a_completion_dist')

# V2: Gender Distribution (FIXED -- clean standardised labels)
fig, ax = plt.subplots(figsize=(7, 4))
gender_counts = df_viz['gender'].value_counts()
bar_cols = ['#E50914' if g == 'Male' else '#221f1f' if g == 'Female' else '#b20710'
            for g in gender_counts.index]
bars = ax.bar(gender_counts.index, gender_counts.values, color=bar_cols)
ax.set_title('Gender Distribution', fontsize=13, fontweight='bold')
ax.set_xlabel('Gender'); ax.set_ylabel('Count')
for bar, v in zip(bars, gender_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+15,
            f'{v:,}', ha='center', fontweight='bold', fontsize=10)
ax.set_ylim(0, gender_counts.max() * 1.15)
save('fig2_8b_gender_dist')

# V3: Subscription Pie
fig, ax = plt.subplots(figsize=(6, 6))
sub = df_viz['subscription_type'].value_counts()
ax.pie(sub.values, labels=sub.index, autopct='%1.1f%%', startangle=140,
       colors=['#E50914', '#b20710', '#221f1f'], textprops={'fontsize': 11})
ax.set_title('Subscription Type Split', fontsize=13, fontweight='bold')
save('fig2_8c_subscription_pie')

# V4: Completion % by Subscription
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df_viz, x='subscription_type', y='completion_percentage',
            palette='Reds', hue='subscription_type', legend=False, ax=ax)
ax.set_title('Completion % by Subscription Type', fontsize=13, fontweight='bold')
ax.set_xlabel('Subscription Type'); ax.set_ylabel('Completion %')
save('fig2_8d_completion_by_sub')

# V5: Watch Time vs Completion %
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(df_viz['watch_time_minutes'], df_viz['completion_percentage'],
           alpha=0.25, s=10, color='#E50914')
ax.set_title('Watch Time vs Completion %', fontsize=13, fontweight='bold')
ax.set_xlabel('Watch Time (minutes)'); ax.set_ylabel('Completion %')
save('fig2_8e_watchtime_scatter')

# V6: Device Heatmap
df_viz2              = df_viz.copy()
raw_dates            = pd.read_csv('netflix_dataset.csv')['watch_date']
df_viz2['watch_month'] = pd.to_datetime(raw_dates, errors='coerce').dt.month
heat = df_viz2.groupby(['device', 'watch_month']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(heat, cmap='Reds', linewidths=0.4, annot=True, fmt='d', ax=ax)
ax.set_title('Device Usage Heatmap by Month', fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Device')
save('fig2_8f_device_heatmap')

# V7: Genre Distribution (FIXED -- top 15, single genres, no overlapping labels)
df_clean = df_viz[~df_viz['genre'].str.contains(',', na=False)]
top15    = df_clean['genre'].value_counts().head(15)
fig, ax  = plt.subplots(figsize=(10, 6))
bar_c    = plt.cm.Reds(np.linspace(0.35, 0.9, 15))[::-1]
ax.barh(top15.index[::-1], top15.values[::-1], color=bar_c)
for i, v in enumerate(top15.values[::-1]):
    ax.text(v + 1, i, str(v), va='center', fontsize=9)
ax.set_title('Top 15 Genre Distribution', fontsize=13, fontweight='bold')
ax.set_xlabel('Count'); ax.set_ylabel('Genre')
ax.set_xlim(0, top15.max() * 1.12)
save('fig2_8g_genre_dist')

# V8: Bandwidth vs Rating
fig, ax = plt.subplots(figsize=(8, 5))
pal_sub = {'basic': '#b20710', 'standard': '#E50914', 'premium': '#ff6b6b'}
for st, grp in df_viz.groupby('subscription_type'):
    ax.scatter(grp['bandwidth_mbps'], grp['rating'], alpha=0.3, s=10,
               label=st, color=pal_sub.get(st, '#999'))
ax.legend()
ax.set_title('Bandwidth vs Rating (by Subscription Type)', fontsize=13, fontweight='bold')
ax.set_xlabel('Bandwidth (Mbps)'); ax.set_ylabel('Rating')
save('fig2_8h_bandwidth_rating')

# V9: Watch Time by Time of Day
fig, ax  = plt.subplots(figsize=(10, 5))
tod_ord  = df_viz['time_of_day'].value_counts().index
sns.boxplot(data=df_viz, x='time_of_day', y='watch_time_minutes',
            order=tod_ord, palette='Reds', hue='time_of_day', legend=False, ax=ax)
ax.set_title('Watch Time by Time of Day', fontsize=13, fontweight='bold')
ax.set_xlabel('Time of Day'); ax.set_ylabel('Watch Time (minutes)')
plt.xticks(rotation=20, ha='right')
save('fig2_8i_watchtime_timeofday')

# V10: Completion % by Content Type
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=df_viz, x='content_type', y='completion_percentage',
            palette='Reds', hue='content_type', legend=False, ax=ax)
ax.set_title('Completion % by Content Type', fontsize=13, fontweight='bold')
ax.set_xlabel('Content Type'); ax.set_ylabel('Completion %')
plt.xticks(rotation=15, ha='right')
save('fig2_8j_completion_contenttype')

# ================================================================
#  SUMMARY
# ================================================================
banner('DONE', 'ALL SECTIONS COMPLETE')
print(f'  Records        : {df.shape[0]:,}')
print(f'  Features       : {len(feat_cols)}')
print(f'  Target         : completion_percentage')
print(f'  Best model     : {best_name}  R2={best["R2"]:.4f}  MAE={best["MAE"]:.4f}')
print(f'  PCA PC1+PC2    : {sum(pca2.explained_variance_ratio_)*100:.2f}% variance')
print(f'\n  Outputs saved to: ./outputs/')
print(f'  Run dashboard : streamlit run dashboard.py')
print(f'\n{"="*65}')