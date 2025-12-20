import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LSTM, Bidirectional, Concatenate
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers
import warnings
warnings.filterwarnings('ignore')


# ---------- Load & basic preprocessing ----------
df = pd.read_csv('academics3.csv')
sem_cols = [c for c in df.columns if c.startswith('Semester')]
for c in sem_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# Slope trend label (same as before)
x = np.arange(len(sem_cols))
def slope_row(row):
    y = row[sem_cols].values.astype(float)
    if np.isnan(y).any():
        # fallback to mean slope 0
        y = np.nan_to_num(y, nan=np.nanmean(y))
    m, _ = np.polyfit(x, y, 1)
    return m

df['slope'] = df.apply(slope_row, axis=1)
def label_from_slope(s):
    if s > 0.5:
        return 'improving'
    elif s < -0.5:
        return 'deteriorating'
    else:
        return 'stable'
df['label'] = df['slope'].apply(label_from_slope)

# additional sequence features: first/last semester and delta
if len(sem_cols) >= 2:
    df['first_sem'] = df[sem_cols[0]]
    df['last_sem'] = df[sem_cols[-1]]
    df['last_minus_first'] = df['last_sem'] - df['first_sem']
else:
    df['first_sem'] = df[sem_cols].mean(axis=1)
    df['last_sem'] = df['first_sem']
    df['last_minus_first'] = 0

# Numeric features
num_features = ['Study hours', 'Attendance percentage', 'Total aggregate', 'No. of backlogs']
for f in num_features:
    if f in df.columns:
        df[f] = pd.to_numeric(df[f], errors='coerce')

# Device flags
df['uses_laptop'] = df['Device used for studing'].str.contains('Laptops', na=False).astype(int)
df['uses_mobile'] = df['Device used for studing'].str.contains('Mobile', na=False).astype(int)
df['uses_textbooks'] = df['Device used for studing'].str.contains('Text books', na=False).astype(int)

# Binary columns
df['internet_yes'] = df['Internet access(yes/no)'].map({'yes':1,'no':0})
df['extra_yes'] = df['Extracurricular activities(yes/no)'].map({'yes':1,'no':0})
df['library_yes'] = df['Library Usage'].map({'yes':1,'no':0})

# Ordinal mappings
sleep_map = {'<2 hrs':0,'2-4 hrs':1,'4-6 hrs':2,'6-8 hrs':3,'>8 hrs':4}
df['sleep_ord'] = df['Sleep hours'].map(sleep_map).fillna(2)
eng_map = {'Low':0,'Medium':1,'High':2}
df['class_eng'] = df['Classroom engagement level'].map(eng_map).fillna(1)
df['peer_inter'] = df['Peer interaction level'].map(eng_map).fillna(1)

# Gender one-hot
df = pd.concat([df, pd.get_dummies(df['Gender'], prefix='gender')], axis=1)

# Semester summary
df['sem_mean'] = df[sem_cols].mean(axis=1)
df['sem_std'] = df[sem_cols].std(axis=1)

# feature list
features = [f for f in num_features if f in df.columns]
# do NOT include the exact `slope` feature (used for labelling) to avoid leakage
features += ['first_sem','last_sem','last_minus_first']
features += ['uses_laptop','uses_mobile','uses_textbooks','internet_yes','extra_yes','library_yes','sleep_ord','class_eng','peer_inter']
features += [c for c in df.columns if c.startswith('gender_')]
features += ['sem_mean','sem_std']

X_static = df[features].fillna(0)
le = LabelEncoder()
y = le.fit_transform(df['label'])

# train/test split
X_train_s, X_test_s, y_train, y_test, idx_train, idx_test = train_test_split(
    X_static, y, df.index, stratify=y, test_size=0.25, random_state=42)

# scale static features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_s)
X_test_scaled = scaler.transform(X_test_s)

# compute class weights to reduce bias and help minority classes
classes = np.unique(y_train)
class_weights_values = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight_dict = {int(c): w for c, w in zip(classes, class_weights_values)}

# apply SMOTE to training data to balance classes for tree models
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_train_scaled, y_train)


# ---------- Random Forest (with class_weight) ----------
rf = RandomForestClassifier(random_state=42)
param_grid = {'n_estimators':[200,400], 'max_depth':[None,12,20], 'min_samples_leaf':[1,3,5]}
clf_rf = GridSearchCV(rf, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
clf_rf.fit(X_resampled, y_resampled)
print('Random Forest best params:', clf_rf.best_params_)
rf_pred = clf_rf.predict(X_test_scaled)
print('Random Forest Classification Report:')
print(classification_report(y_test, rf_pred, target_names=le.classes_))


# ---------- XGBoost (use sample weights derived from class weights) ----------
# build sample weights for training examples (still useful alongside SMOTE)
sample_weight_train = np.array([class_weight_dict[int(c)] for c in y_resampled])

xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42, n_jobs=4)
param_grid_xgb = {'n_estimators':[200,400], 'max_depth':[3,6,10], 'learning_rate':[0.1,0.01,0.03]}
clf_xgb = GridSearchCV(xgb, param_grid_xgb, cv=5, scoring='f1_macro', n_jobs=-1)
# fit on resampled data and pass sample weights
clf_xgb.fit(X_resampled, y_resampled, sample_weight=sample_weight_train)
print('XGBoost best params:', clf_xgb.best_params_)
xgb_pred = clf_xgb.predict(X_test_scaled)
print('XGBoost Classification Report:')
print(classification_report(y_test, xgb_pred, target_names=le.classes_))


# ---------- BiLSTM hybrid: sequence branch + static branch ----------
# prepare sequence data (semesters)
seq_data = df[sem_cols].fillna(method='ffill', axis=1).fillna(0).values
scaler_seq = MinMaxScaler()
seq_scaled = scaler_seq.fit_transform(seq_data)
seq_scaled = seq_scaled.reshape((seq_scaled.shape[0], seq_scaled.shape[1], 1))

# split sequence to match earlier indices
X_seq_train = seq_scaled[idx_train]
X_seq_test = seq_scaled[idx_test]

# one-hot labels for Keras
num_classes = len(le.classes_)
y_train_o = to_categorical(y_train, num_classes)
y_test_o = to_categorical(y_test, num_classes)

# build hybrid model
timesteps = seq_scaled.shape[1]
static_input = Input(shape=(X_train_scaled.shape[1],), name='static_input')
seq_input = Input(shape=(timesteps,1), name='seq_input')

seq_branch = Bidirectional(LSTM(64, return_sequences=False, kernel_regularizer=regularizers.l2(1e-4)))(seq_input)
seq_branch = Dropout(0.4)(seq_branch)

static_branch = Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(static_input)
static_branch = Dropout(0.3)(static_branch)

merged = Concatenate()([seq_branch, static_branch])
merged = Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(merged)
merged = Dropout(0.4)(merged)
output = Dense(num_classes, activation='softmax')(merged)

model = Model(inputs=[seq_input, static_input], outputs=output)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

es = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

# prepare validation split
from sklearn.model_selection import train_test_split as tts
X_seq_tr, X_seq_val, X_stat_tr, X_stat_val, y_tr, y_val = tts(
    X_seq_train, X_train_scaled, y_train_o, test_size=0.15, random_state=42, stratify=y_train)

# compute keras class_weight mapping
from sklearn.utils.class_weight import compute_class_weight as cw
cw_vals = cw(class_weight='balanced', classes=np.unique(np.argmax(y_tr, axis=1)), y=np.argmax(y_tr, axis=1))
cw_dict = {i: w for i, w in enumerate(cw_vals)}

model.fit([X_seq_tr, X_stat_tr], y_tr, validation_data=([X_seq_val, X_stat_val], to_categorical(np.argmax(y_val, axis=1), num_classes)),
          epochs=80, batch_size=32, callbacks=[es, rlr], class_weight=cw_dict, verbose=1)

# Evaluate on test
y_lstm_pred_proba = model.predict([X_seq_test, X_test_scaled])
y_lstm_pred = np.argmax(y_lstm_pred_proba, axis=1)
print('BiLSTM Classification Report:')
print(classification_report(y_test, y_lstm_pred, target_names=le.classes_))


# --- Recommendations and per-student printing helpers ---
def generate_recommendations(sample):
    recs = []
    def _num(k):
        try:
            return float(sample.get(k, 0))
        except Exception:
            return 0

    study = _num('Study hours')
    if study < 4:
        recs.append('Increase study time: aim for 4+ hours/day with focused sessions (Pomodoro).')

    att = _num('Attendance percentage')
    if att < 75:
        recs.append('Improve attendance to >=75%; review missed lectures from recordings or notes.')

    backlogs = _num('No. of backlogs')
    if backlogs > 0:
        recs.append('Clear backlogs early: prioritise weak subjects and get tutor/instructor help.')

    if int(sample.get('uses_textbooks', 0)) == 0:
        recs.append('Use textbooks and reference material to strengthen fundamentals.')

    if int(sample.get('library_yes', 0)) == 0:
        recs.append('Use the library for focused study time and access to resources.')

    if int(sample.get('internet_yes', 0)) == 0:
        recs.append('Improve reliable internet access (campus/library) for online learning resources.')

    if int(sample.get('sleep_ord', 2)) < 2:
        recs.append('Improve sleep towards 6–8 hours nightly for better concentration and memory.')

    if int(sample.get('class_eng', 1)) < 1:
        recs.append('Increase classroom engagement: ask questions and participate in discussions.')

    if int(sample.get('peer_inter', 1)) < 1:
        recs.append('Form or join study groups to reinforce learning by teaching others.')

    if _num('sem_mean') < 50:
        recs.append('Seek tutoring/mentoring for core concepts rather than rote practice.')

    if len(recs) == 0:
        recs.append('Keep up the good habits: balanced study, attendance, engagement, and rest.')

    return recs


def _format_val(v):
    if isinstance(v, (np.bool_, bool)):
        return int(v)
    return v


def print_individual_by_df_index(df_index):
    # find position in test split
    try:
        pos = list(idx_test).index(df_index)
    except ValueError:
        print(f"Index {df_index} not found in test set.")
        return
    sample = X_test_s.iloc[pos]
    print(f"\nStudent (df index) {df_index} — feature values:")
    for name in X_test_s.columns:
        print(f" - {name}: {_format_val(sample.get(name))}")

    preds = {}
    try:
        preds['RandomForest'] = le.classes_[rf_pred[pos]]
    except Exception:
        preds['RandomForest'] = 'n/a'
    try:
        preds['XGBoost'] = le.classes_[xgb_pred[pos]]
    except Exception:
        preds['XGBoost'] = 'n/a'
    try:
        preds['BiLSTM'] = le.classes_[y_lstm_pred[pos]]
    except Exception:
        preds['BiLSTM'] = 'n/a'

    print('Predictions:')
    for k, v in preds.items():
        print(f" - {k}: {v}")

    print('Recommendations:')
    for r in generate_recommendations(sample):
        print(f" - {r}")


# By default show a few test set examples with full feature names + recommendations
n_show = min(5, len(X_test_s))
print(f"\nShowing {n_show} test samples with full feature names and recommendations:")
for i in range(n_show):
    df_idx = idx_test[i]
    print_individual_by_df_index(df_idx)

print('Done')
