# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap

pd.set_option('display.max_columns', None)
shap.initjs()

full_data = pd.read_csv('C:\\Users\\steid\\Downloads\\HOF_Model_Pitcher_Stats_Full.csv')
# Filter players with less than 50 games pitched
full_data = full_data[full_data['G'] >= 50]
# Remove players who debuted before 1898 (to focus on modern era)
full_data = full_data[full_data['debut'] >= '1898-01-01']
# Correct Lefty Grove
if 'grovele01' in full_data['playerID'].values:
    full_data.loc[full_data['playerID'] == 'grovele01', 'inducted'] = 'Y'
# # Cap Cy Young Awards at 3+ to prevent overfitting on extreme values
# full_data['CYA_capped'] = full_data['Cy Young Award'].clip(upper=3)

# Categorize 'inducted' column
full_data.loc[full_data['inducted'].isna() | (full_data['inducted'] == 'N'), 'inducted'] = 0
full_data.loc[full_data['inducted'] == 'Y', 'inducted'] = 1
# Categorize throws columns: R = 1, L = 2, S = 3
full_data.loc[full_data['throws'] == 'R', 'throws'] = 1
full_data.loc[full_data['throws'] == 'L', 'throws'] = 2
# Convert throws columns to numeric type
full_data['throws'] = pd.to_numeric(full_data['throws'])
# Convert career_midpoint to 'years since 1900' for better scaling
full_data['career_midpoint'] = pd.to_numeric(full_data['career_midpoint']) - 1900

# Add forgotten K/BB feature
full_data['K_per_BB'] = full_data['SO'] / full_data['BB']

# Add a column for players on the current ballot
full_data['on_current_ballot'] = 0  # Initialize column with 0
current_ballot_players = ['hamelco01', 'buehrma01', 'pettian01', 'rodrifr03', 'gonzagi01', 'hernafe02', 'porceri01']
full_data.loc[full_data['playerID'].isin(current_ballot_players), 'on_current_ballot'] = 1

# # Add a 'played_for_yankees' column
# full_data['played_for_yankees'] = 0
# full_data.loc[full_data['teamID'].str.contains('NYA'), 'played_for_yankees'] = 1
# # Could add a 'played_in_negro_leagues' column
# Remove confounding data point of Roger Clemens
full_data = full_data[full_data['playerID'] != 'clemero02']
# Clean the data - handle infinite and NaN values
# Replace infinite and NaN values with 0
full_data.replace([np.inf, -np.inf], np.nan, inplace=True)
full_data.fillna(0, inplace=True)

print("\nData shape after cleaning:", full_data.shape)
full_data.head(10)

# %%
# ### Run xgboost model to display shap plots
# y = full_data['inducted']
# X = full_data.drop(columns=['inducted', 'playerID','name', 'teamID', 'yearid', 'votedBy', 'ballots', 'year_on_ballot', 'debut', 'finalGame', 'bats'])

# # Train XGBoost model using scale_pos_weight
# model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
# model.fit(X, y)
# y_pred = model.predict(X)
# accuracy = np.mean(y_pred == y)
# print(f'Accuracy: {accuracy:.2f}')

# # SHAP values
# explainer = shap.Explainer(model)
# shap_values = explainer(X)
# shap.summary_plot(shap_values, X)
# # shap.plots.force(shap_values)

# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, classification_report, brier_score_loss
import xgboost as xgb
from pygam import LogisticGAM, s, f, te
import matplotlib.pyplot as plt
import seaborn as sns

# Specify features to use in models
# Modify this list to include/exclude features as needed
CONTINUOUS_FEATURES = [
    'bWAR',
     # 'fWAR', 
    'W',
    'WinPct',
    'ERA+',
    'FIP',
    'SO',
    'G',
    'GS',
    'SV',
    'CG',
    'SHO',
    'K_per_BB',
    'Peak_5yr_bWAR',
    'Peak_7yr_bWAR',
    'IP',
    'WHIP',
    'BAA',
    'career_length',
    'Cy Young Award',
    # 'CYA_capped', # Prevent overfitting on extreme Cy Young counts
    'Gold Glove',
    'Most Valuable Player',
    'Pitching Triple Crown',
    'Reliever of the Year Award',
    'Rookie of the Year',
    'CYA_Top5',
    'AllStar'
]

# CATEGORICAL_FEATURES = [
#   'throws',
#   'played_for_yankees'
# ]

# ============================================================================
# GAM CONFIGURATION: MANUAL INTERACTION TERMS
# ============================================================================
# Define interaction terms for GAM using tensor products te()

GAM_INTERACTIONS = [
    # Contextualize counting stats by era
    ('career_midpoint', 'IP'),  # Career midpoint × longevity
    ('career_midpoint', 'SHO'),
    ('career_midpoint', 'CG'),  
    ('career_midpoint', 'W'),
    ('career_midpoint', 'SO'),
    ('ERA+', 'IP') # Dominance vs longevity
]

# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_data(df):
    """Prepare data for modeling"""
    # Filter to players who have appeared on ballot or are on current ballot
    # (exclude players who never appeared and aren't currently eligible)
    modeling_data = df.copy()# [(df['first_year_on_ballot'] > 0) | (df['on_current_ballot'] == 1)].copy()
    
    # Create feature matrix
    all_features = CONTINUOUS_FEATURES# + CATEGORICAL_FEATURES
    X = modeling_data[all_features].copy()
    y = modeling_data['inducted'].copy()
    
    # For time-based splitting
    time_var = modeling_data['first_year_on_ballot'].copy()
    
    # Identify current ballot players
    current_ballot_mask = modeling_data['on_current_ballot'] == 1
    
    return X, y, time_var, current_ballot_mask, modeling_data

X, y, time_var, current_ballot_mask, modeling_data = prepare_data(full_data)

# Split into decided cases and current ballot
X_decided = X[~current_ballot_mask]
y_decided = y[~current_ballot_mask]
time_decided = time_var[~current_ballot_mask]

X_current = X[current_ballot_mask]
modeling_data_current = modeling_data[current_ballot_mask]

print(f"Total modeling samples: {len(X)}")
print(f"Decided cases: {len(X_decided)}")
print(f"Current ballot players: {len(X_current)}")
print(f"Induction rate (decided): {y_decided.mean():.2%}")

# ============================================================================
# PART 1: GAM MODEL - COUNTERFACTUAL ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("PART 1: GAM MODEL FOR COUNTERFACTUAL ANALYSIS")
print("="*80)

def build_gam_formula(X_columns, interactions=None):
    """
    Build GAM formula with smooth terms for continuous features,
    linear terms for categorical features, and interaction terms
    """
    terms = []
    feature_to_idx = {col: idx for idx, col in enumerate(X_columns)}
    
    # Add smooth terms for continuous features
    for feat in CONTINUOUS_FEATURES:
        if feat in X_columns:
            idx = feature_to_idx[feat]
            terms.append(s(idx))
    
    # # Add linear terms for categorical features
    # for feat in CATEGORICAL_FEATURES:
    #     if feat in X_columns:
    #         idx = feature_to_idx[feat]
    #         terms.append(f(idx))
    
    # Add interaction terms (tensor products)
    if interactions:
        for feat1, feat2 in interactions:
            if feat1 in X_columns and feat2 in X_columns:
                idx1 = feature_to_idx[feat1]
                idx2 = feature_to_idx[feat2]
                terms.append(te(idx1, idx2))
    
    return terms

# Build and fit GAM on ALL data (for counterfactual analysis)
gam_terms = build_gam_formula(X.columns, GAM_INTERACTIONS)
# Build and fit GAM on ALL data (for counterfactual analysis)
if len(gam_terms) > 0:
    gam_formula = gam_terms[0]
    for term in gam_terms[1:]:
        gam_formula = gam_formula + term
else:
    raise ValueError("No GAM terms were created. Check your feature lists.")

gam_full = LogisticGAM(gam_formula)
gam_full.gridsearch(X.values, y.values)

print(f"\nGAM fitted on all {len(X)} samples")
print(f"AIC: {gam_full.statistics_['AIC']:.2f}")
print(f"Pseudo R-squared: {gam_full.statistics_['pseudo_r2']['explained_deviance']:.3f}")

# Generate Hall of Fame worthiness scores (0-100)
hof_scores = gam_full.predict_proba(X.values) * 100

# Add scores to modeling data
modeling_data['hof_worthiness_score'] = hof_scores

# ============================================================================
# GAM ANALYSIS: IDENTIFY INTERESTING CASES
# ============================================================================

print("\n" + "-"*80)
print("COUNTERFACTUAL ANALYSIS: Questionable Inductees & Overlooked Players")
print("-"*80)

# Hall of Famers with low scores (questionable inductees)
hof_members = modeling_data[modeling_data['inducted'] == 1].copy()
hof_members_sorted = hof_members.sort_values('hof_worthiness_score')

print("\nLowest-scoring Hall of Famers (potentially questionable inductees):")
print(hof_members_sorted[['name', 'hof_worthiness_score', 'bWAR', 'W', 'Cy Young Award']].head(10))

# Non-Hall of Famers with high scores (overlooked/committee candidates)
non_hof = modeling_data[modeling_data['inducted'] == 0].copy()
non_hof_sorted = non_hof.sort_values('hof_worthiness_score', ascending=False)

print("\nHighest-scoring non-Hall of Famers (overlooked/committee candidates):")
print(non_hof_sorted[['name', 'hof_worthiness_score', 'bWAR', 'W', 'on_current_ballot']].head(15))

# ============================================================================
# GAM VISUALIZATION: PARTIAL DEPENDENCE PLOTS
# ============================================================================

def plot_gam_partial_dependence(gam, X, feature_names, n_features=6):
    """Plot partial dependence for top continuous features"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    continuous_indices = [i for i, feat in enumerate(feature_names) 
                         if feat in CONTINUOUS_FEATURES][:n_features]
    
    for plot_idx, feat_idx in enumerate(continuous_indices):
        ax = axes[plot_idx]
        XX = gam.generate_X_grid(term=feat_idx)
        ax.plot(XX[:, feat_idx], gam.partial_dependence(term=feat_idx, X=XX))
        ax.plot(XX[:, feat_idx], gam.partial_dependence(term=feat_idx, X=XX, width=.95)[1], c='r', ls='--')
        ax.set_xlabel(feature_names[feat_idx])
        ax.set_ylabel('Partial dependence')
        ax.set_title(f'Effect of {feature_names[feat_idx]} on HoF probability')
    
    plt.tight_layout()
    return fig

# Uncomment to generate plots:
# fig = plot_gam_partial_dependence(gam_full, X.values, X.columns.tolist())
# plt.savefig('gam_partial_dependence.png', dpi=300, bbox_inches='tight')
# plt.show()

# %%
# # Plot bWAR, wins, and ERA+ vs HOF Score with HOFers blue and non-HOFers red
# plt.figure(figsize=(18, 5))
# for i, feature in enumerate(['bWAR', 'W', 'ERA+']):
#     plt.subplot(1, 3, i+1)
#     sns.scatterplot(data=output_df, x=feature, y='HOF_score', hue='inducted_YN', palette={'Y': 'blue', 'N': 'red'}, alpha=0.7)
#     # Annotate Clemens, Tiant, Paige, Wilhelm, Lemon, Bunning
#     if output_df['name'].str.contains('Roger Clemens' or 'Luis Tiant' or 'Satchel Paige' or 'Hoyt Wilhelm' or 'Bob Lemon' or 'Jim Bunning').any():
#         for _, row in output_df[output_df['name'].str.contains('Clemens|Tiant|Paige|Wilhelm|Lemon|Bunning', case=False, na=False)].iterrows():
#             plt.text(row[feature], row['HOF_score'], row['name'], fontsize=9)
#     plt.title(f'HOF Score vs {feature}')
#     plt.xlabel(feature)
#     plt.ylabel('HOF Worthiness Score')
#     plt.legend(title='Inducted')
# plt.tight_layout()
# plt.show()

# %%
# ============================================================================
# PART 2: XGBOOST WITH TIME-BASED CROSS-VALIDATION
# ============================================================================

print("\n" + "="*80)
print("PART 2: XGBOOST MODEL WITH TIME-BASED CROSS-VALIDATION")
print("="*80)

# Create time-based folds for cross-validation
# We'll create custom folds based on first_year_on_ballot

def create_time_folds(time_var, n_folds=4):
    """
    Create time-based train/test splits
    Each fold trains on earlier years, tests on later years
    """
    # Get unique years and sort
    unique_years = sorted(time_var[time_var > 0].unique())
    
    if len(unique_years) < n_folds + 1:
        n_folds = len(unique_years) - 1
    
    # Create roughly equal-sized temporal chunks
    years_per_fold = len(unique_years) // (n_folds + 1)
    
    folds = []
    for i in range(n_folds):
        split_year = unique_years[(i + 1) * years_per_fold]
        train_idx = time_var[time_var < split_year].index
        test_idx = time_var[(time_var >= split_year) & 
                           (time_var < unique_years[min((i + 2) * years_per_fold, 
                                                        len(unique_years) - 1)])].index
        folds.append((train_idx, test_idx))
    
    return folds

# Create folds on decided cases only
time_folds = create_time_folds(time_decided, n_folds=4)

print(f"\nCreated {len(time_folds)} time-based folds")
for i, (train_idx, test_idx) in enumerate(time_folds):
    train_years = time_decided[train_idx]
    test_years = time_decided[test_idx]
    print(f"Fold {i+1}: Train on {train_years.min():.0f}-{train_years.max():.0f} "
          f"({len(train_idx)} samples), "
          f"Test on {test_years.min():.0f}-{test_years.max():.0f} "
          f"({len(test_idx)} samples)")

# ============================================================================
# XGBOOST MANUAL INTERACTION TERMS
# ============================================================================
# Create interaction features for XGBoost
# Add polynomial or multiplicative interactions here

def create_xgb_interactions(X_df):
    X_with_interactions = X_df.copy()
    
    # ADD ERA-CONTEXTUALIZED INTERACTIONS (matching your GAM approach)
    if 'career_midpoint' in X_df.columns:
        if 'W' in X_df.columns:
            X_with_interactions['era_x_wins'] = X_df['career_midpoint'] * X_df['W']
        if 'SO' in X_df.columns:
            X_with_interactions['era_x_SO'] = X_df['career_midpoint'] * X_df['SO']
        if 'CG' in X_df.columns:
            X_with_interactions['era_x_CG'] = X_df['career_midpoint'] * X_df['CG']
        if 'SHO' in X_df.columns:
            X_with_interactions['era_x_SHO'] = X_df['career_midpoint'] * X_df['SHO']
    
    # Reliever contextualization
    if 'G' in X_df.columns and 'IP' in X_df.columns:
        X_with_interactions['g_per_ip'] = X_df['G'] / (X_df['IP'] + 1)  # +1 to avoid division by zero
    
    return X_with_interactions

# Apply interactions to decided cases
X_decided_interact = create_xgb_interactions(X_decided)

# ============================================================================
# CROSS-VALIDATION WITH XGBOOST
# ============================================================================

# XGBoost parameters - adjust as needed
xgb_params = {
    'max_depth': 3, # Reduced from 4 to 3
    'learning_rate': 0.03, # Reduced from 0.05 to 0.03
    'n_estimators': 300, # Increased from 200 to 300
    'min_child_weight': 5,  # Require more samples per leaf
    'colsample_bytree': 0.8,  # Use 80% of features per tree to increase diversity
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'scale_pos_weight': 3,  # Manual value instead of automatic (16:1)
    'random_state': 26 # For year of election
}

cv_results = []
cv_predictions = []

for fold_idx, (train_idx, test_idx) in enumerate(time_folds):
    print(f"\n--- Fold {fold_idx + 1} ---")
    
    # Get train/test data for this fold
    X_train_fold = X_decided_interact.loc[train_idx]
    y_train_fold = y_decided.loc[train_idx]
    X_test_fold = X_decided_interact.loc[test_idx]
    y_test_fold = y_decided.loc[test_idx]
    
    # Train XGBoost
    model = xgb.XGBClassifier(**xgb_params)
    model.fit(
        X_train_fold, 
        y_train_fold,
        eval_set=[(X_test_fold, y_test_fold)],
        verbose=False
    )
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test_fold)[:, 1]
    y_pred = model.predict(X_test_fold)
    
    # Metrics
    auc = roc_auc_score(y_test_fold, y_pred_proba)
    brier = brier_score_loss(y_test_fold, y_pred_proba)
    
    print(f"AUC: {auc:.3f}, Brier Score: {brier:.3f}")
    
    cv_results.append({
        'fold': fold_idx + 1,
        'auc': auc,
        'brier': brier,
        'n_train': len(train_idx),
        'n_test': len(test_idx)
    })
    
    # Store predictions for analysis
    cv_predictions.extend(zip(test_idx, y_test_fold, y_pred_proba))

cv_df = pd.DataFrame(cv_results)
print("\n" + "-"*80)
print("Cross-Validation Results Summary:")
print(cv_df)
print(f"\nMean AUC: {cv_df['auc'].mean():.3f} (+/- {cv_df['auc'].std():.3f})")
print(f"Mean Brier Score: {cv_df['brier'].mean():.3f} (+/- {cv_df['brier'].std():.3f})")

# %%
# ============================================================================
# FINAL MODEL: TRAIN ON ALL DECIDED CASES
# ============================================================================

print("\n" + "="*80)
print("TRAINING FINAL MODELS ON ALL DECIDED CASES")
print("="*80)

# Train final XGBoost model on all decided cases
final_xgb = xgb.XGBClassifier(**xgb_params)
final_xgb.fit(X_decided_interact, y_decided, verbose=False)

print(f"\nFinal XGBoost model trained on {len(X_decided_interact)} decided cases")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X_decided_interact.columns,
    'importance': final_xgb.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features (XGBoost):")
print(feature_importance.head(10))

# ============================================================================
# PREDICTIONS FOR CURRENT BALLOT PLAYERS
# ============================================================================

print("\n" + "="*80)
print("PREDICTIONS FOR CURRENT BALLOT PLAYERS")
print("="*80)

if len(X_current) > 0:
    # Apply same interactions to current ballot players
    X_current_interact = create_xgb_interactions(X_current)
    
    # Get predictions from both models
    gam_probs = gam_full.predict_proba(X_current.values) * 100
    xgb_probs = final_xgb.predict_proba(X_current_interact)[:, 1] * 100
    
    # Create results dataframe
    current_predictions = modeling_data_current[['name', 'bWAR', 'W', 'Cy Young Award', 
                                                  'Peak_5yr_bWAR', 'year_on_ballot']].copy()
    current_predictions['GAM_Score'] = gam_probs
    current_predictions['XGB_Score'] = xgb_probs
    current_predictions['Avg_Score'] = (gam_probs + xgb_probs) / 2
    current_predictions['Model_Agreement'] = abs(gam_probs - xgb_probs)
    
    current_predictions = current_predictions.sort_values('Avg_Score', ascending=False)
    
    print("\nCurrent Ballot Predictions:")
    print(current_predictions.to_string(index=False))
    
    print("\n" + "-"*80)
    print("Model Agreement Analysis:")
    print(f"Average disagreement: {current_predictions['Model_Agreement'].mean():.1f} percentage points")
    
    high_agreement = current_predictions[current_predictions['Model_Agreement'] < 10]
    print(f"\nHigh agreement cases (< 10 pts difference): {len(high_agreement)}")
    if len(high_agreement) > 0:
        print(high_agreement[['name', 'GAM_Score', 'XGB_Score', 'Avg_Score']])
    
else:
    print("No players currently on ballot in dataset")

# ============================================================================
# SAVE RESULTS
# ============================================================================

# Save all worthiness scores
modeling_data[['playerID', 'name', 'inducted', 'on_current_ballot', 
               'hof_worthiness_score', 'bWAR', 'W']].to_csv('hof_worthiness_scores.csv', index=False)

if len(X_current) > 0:
    current_predictions.to_csv('current_ballot_predictions.csv', index=False)

print("\n" + "="*80)
print("Analysis complete! Results saved to CSV files.")
print("="*80)

# %%
# Plot the xgboost prediction vs key stats with HOFers in blue and non-HOFers in red
plt.figure(figsize=(18, 5))
for i, feature in enumerate(['bWAR', 'W', 'ERA+']):
    plt.subplot(1, 3, i+1)
    sns.scatterplot(data=modeling_data, x=feature, y='hof_worthiness_score', hue='inducted', palette={1: 'blue', 0: 'red'}, alpha=0.7)
    plt.title(f'HOF Worthiness Score vs {feature}')
    plt.xlabel(feature)
    plt.ylabel('HOF Worthiness Score')
    plt.legend(title='Inducted', labels=['No', 'Yes'])
plt.tight_layout()
plt.show()


