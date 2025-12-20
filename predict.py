import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier


def choose_option(prompt, options):
    print(prompt)
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        v = input(f"Enter number (1-{len(options)}): ")
        if v.isdigit() and 1 <= int(v) <= len(options):
            return options[int(v)-1]
        print("Invalid choice, try again.")


def yes_no(prompt):
    while True:
        v = input(f"{prompt} (y/n): ").strip().lower()
        if v in ('y','n'):
            return 1 if v=='y' else 0
        print('Enter y or n.')


def main():
    df = pd.read_csv('academics3.csv')

    # detect semester columns
    sem_cols = [c for c in df.columns if c.startswith('Semester')]

    # recreate mappings used in training
    sleep_map = {'<2 hrs':0,'2-4 hrs':1,'4-6 hrs':2,'6-8 hrs':3,'>8 hrs':4}
    eng_map = {'Low':0,'Medium':1,'High':2}

    # Build feature list to match training
    num_features = ['Study hours', 'Attendance percentage', 'Total aggregate', 'No. of backlogs']
    features = [f for f in num_features if f in df.columns]
    features += ['first_sem','last_sem','last_minus_first']
    features += ['uses_laptop','uses_mobile','uses_textbooks','internet_yes','extra_yes','library_yes','sleep_ord','class_eng','peer_inter']
    gender_cols = [c for c in df.columns if c.startswith('gender_')]
    features += gender_cols
    features += ['sem_mean','sem_std']

    # Ask user for input values
    print('\n--- Student input for prediction ---')

    # semesters
    n_sems = len(sem_cols)
    print(f"Provide semester aggregates for {n_sems} semesters.")
    sem_vals = []
    for i, col in enumerate(sem_cols, 1):
        while True:
            v = input(f"Semester {i} aggregate (or blank to skip/0): ").strip()
            if v == '':
                sem_vals.append(0.0)
                break
            try:
                sem_vals.append(float(v))
                break
            except:
                print('Enter a numeric value.')

    first_sem = sem_vals[0] if len(sem_vals) > 0 else 0.0
    last_sem = sem_vals[-1] if len(sem_vals) > 0 else 0.0
    last_minus_first = last_sem - first_sem
    sem_mean = np.mean(sem_vals)
    sem_std = np.std(sem_vals)

    # numeric features
    def get_float(name, default=0.0):
        while True:
            v = input(f"{name} (numeric, blank for {default}): ").strip()
            if v=='':
                return float(default)
            try:
                return float(v)
            except:
                print('Enter a numeric value')

    vals = {}
    for f in num_features:
        if f in df.columns:
            if f == 'Study hours':
                study_opts = ['<1 hr', '1-2 hrs', '2-3 hrs', '3-4 hrs', '4-5 hrs', '5-6 hrs', '>6 hrs']
                choice = choose_option('Select Study hours range:', study_opts)
                study_map = {'<1 hr':0.5, '1-2 hrs':1.5, '2-3 hrs':2.5, '3-4 hrs':3.5, '4-5 hrs':4.5, '5-6 hrs':5.5, '>6 hrs':6.5}
                vals[f] = study_map.get(choice, 0.0)
            else:
                vals[f] = get_float(f, default=0.0)

    # devices
    print('\nSelect devices used for studying: answer y/n for each')
    uses_laptop = yes_no('Uses Laptops?')
    uses_mobile = yes_no('Uses Mobile?')
    uses_textbooks = yes_no('Uses Text books?')

    internet_yes = yes_no('Internet access (yes)?')
    extra_yes = yes_no('Participates in extracurricular activities?')
    library_yes = yes_no('Library usage?')

    # sleep and engagement
    sleep_choice = choose_option('Select Sleep hours:', list(sleep_map.keys()))
    sleep_ord = sleep_map.get(sleep_choice, 2)
    class_eng_choice = choose_option('Classroom engagement level:', ['Low','Medium','High'])
    class_eng = eng_map.get(class_eng_choice,1)
    peer_inter_choice = choose_option('Peer interaction level:', ['Low','Medium','High'])
    peer_inter = eng_map.get(peer_inter_choice,1)

    # gender options from dataset
    genders = list(pd.Series(df['Gender'].dropna().unique()))
    gender_opts = genders.copy()
    if 'Other' not in [str(g) for g in gender_opts]:
        gender_opts.append('Other')
    gender_choice = choose_option('Select Gender:', gender_opts)

    # --- Recreate engineered columns for the whole dataset (same as training) ---
    for c in sem_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    if len(sem_cols) >= 2:
        df['first_sem'] = df[sem_cols[0]]
        df['last_sem'] = df[sem_cols[-1]]
        df['last_minus_first'] = df['last_sem'] - df['first_sem']
    else:
        df['first_sem'] = df[sem_cols].mean(axis=1)
        df['last_sem'] = df['first_sem']
        df['last_minus_first'] = 0

    for f in num_features:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f], errors='coerce')

    df['uses_laptop'] = df.get('Device used for studing', '').astype(str).str.contains('Laptops', na=False).astype(int)
    df['uses_mobile'] = df.get('Device used for studing', '').astype(str).str.contains('Mobile', na=False).astype(int)
    df['uses_textbooks'] = df.get('Device used for studing', '').astype(str).str.contains('Text books', na=False).astype(int)

    df['internet_yes'] = df.get('Internet access(yes/no)').map({'yes':1,'no':0})
    df['extra_yes'] = df.get('Extracurricular activities(yes/no)').map({'yes':1,'no':0})
    df['library_yes'] = df.get('Library Usage').map({'yes':1,'no':0})

    df['sleep_ord'] = df.get('Sleep hours').map(sleep_map).fillna(2)
    df['class_eng'] = df.get('Classroom engagement level').map(eng_map).fillna(1)
    df['peer_inter'] = df.get('Peer interaction level').map(eng_map).fillna(1)

    df = pd.concat([df, pd.get_dummies(df.get('Gender'), prefix='gender')], axis=1)

    df['sem_mean'] = df[sem_cols].mean(axis=1)
    df['sem_std'] = df[sem_cols].std(axis=1)

    # recompute feature list (match training order)
    features = [f for f in num_features if f in df.columns]
    features += ['first_sem','last_sem','last_minus_first']
    features += ['uses_laptop','uses_mobile','uses_textbooks','internet_yes','extra_yes','library_yes','sleep_ord','class_eng','peer_inter']
    features += [c for c in df.columns if c.startswith('gender_')]
    features += ['sem_mean','sem_std']

    X_all = pd.DataFrame(df[features].fillna(0), columns=features)

    # assemble feature vector for the single input (in same order)
    x = []
    for f in num_features:
        if f in df.columns:
            x.append(vals.get(f, 0.0))
    x += [first_sem, last_sem, last_minus_first]
    x += [uses_laptop, uses_mobile, uses_textbooks, internet_yes, extra_yes, library_yes, sleep_ord, class_eng, peer_inter]
    # gender one-hot matching training columns
    for gcol in [c for c in df.columns if c.startswith('gender_')]:
        gname = gcol.replace('gender_','')
        x.append(1 if (gender_choice.lower() == str(gname).lower()) else 0)
    x += [sem_mean, sem_std]
    le = LabelEncoder()
    # compute slope-based labels (same method as in train_models.py) if not present
    if 'label' not in df.columns:
        x_idx = np.arange(len(sem_cols))
        def slope_row(row):
            y_vals = row[sem_cols].values.astype(float)
            if np.isnan(y_vals).any():
                y_vals = np.nan_to_num(y_vals, nan=np.nanmean(y_vals))
            m, _ = np.polyfit(x_idx, y_vals, 1)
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

    y = le.fit_transform(df['label'])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    # train a RandomForest on full data
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
    rf.fit(X_scaled, y)

    # prepare user vector
    x_arr = np.array(x).reshape(1, -1)
    x_scaled = scaler.transform(x_arr)

    pred = rf.predict(x_scaled)[0]
    pred_label = le.inverse_transform([pred])[0] if hasattr(le, 'classes_') else str(pred)

    print('\n--- Prediction Result ---')
    print(f'Predicted academic trend: {pred_label}')

    # Build a sample series with full feature names in the same order used for the model
    sample = pd.Series(x, index=features)

    # generate recommendations based on the entered values
    def generate_recommendations(s: pd.Series):
        recs = []
        def _num(k):
            try:
                return float(s.get(k, 0))
            except Exception:
                return 0.0

        study = _num('Study hours') if 'Study hours' in s.index else 0.0
        if study < 4:
            recs.append('Increase study time: aim for 4+ hours/day with focused sessions (Pomodoro).')

        att = _num('Attendance percentage') if 'Attendance percentage' in s.index else 0.0
        if att < 75:
            recs.append('Improve attendance to >=75%; review missed lectures from recordings or notes.')

        backlogs = _num('No. of backlogs') if 'No. of backlogs' in s.index else 0.0
        if backlogs > 0:
            recs.append('Clear backlogs early: prioritise weak subjects and get tutor/instructor help.')

        if int(s.get('uses_textbooks', 0)) == 0:
            recs.append('Use textbooks and reference material to strengthen fundamentals.')

        if int(s.get('library_yes', 0)) == 0:
            recs.append('Use the library for focused study time and access to resources.')

        if int(s.get('internet_yes', 0)) == 0:
            recs.append('Improve reliable internet access (campus/library) for online learning resources.')

        if int(s.get('sleep_ord', 2)) < 2:
            recs.append('Improve sleep towards 6–8 hours nightly for better concentration and memory.')

        if int(s.get('class_eng', 1)) < 1:
            recs.append('Increase classroom engagement: ask questions and participate in discussions.')

        if int(s.get('peer_inter', 1)) < 1:
            recs.append('Form or join study groups to reinforce learning by teaching others.')

        # extracurricular activities suggestions
        extra = int(s.get('extra_yes', 0))
        if extra == 0:
            recs.append('Participate in extracurricular activities to build time-management, motivation, and peer-support.')
        else:
            # if involved in many activities but academics low, suggest balancing
            if study < 4 or att < 75 or _num('sem_mean') < 50:
                recs.append('Balance extracurricular activities with academics: reduce time on activities or delegate responsibilities when needed.')

        if _num('sem_mean') < 50:
            recs.append('Seek tutoring/mentoring for core concepts rather than rote practice.')

        if len(recs) == 0:
            recs.append('Maintain current good practices: balanced study, attendance, engagement, and rest.')

        return recs

    print('\nRecommendations:')
    for r in generate_recommendations(sample):
        print(f" - {r}")

    if pred_label == 'deteriorating':
        # approximate local contribution using (x - mean) * feature_importances
        importances = rf.feature_importances_
        means = X_scaled.mean(axis=0)
        contrib = (x_scaled.flatten() - means) * importances
        # consider only behavioral features as possible causes (including extracurricular)
        behavioral = ['internet_yes', 'class_eng', 'peer_inter', 'sleep_ord', 'extra_yes']
        if 'Study hours' in features:
            behavioral.append('Study hours')
        indices = [i for i, f in enumerate(features) if f in behavioral]
        if not indices:
            print('No behavioral features available to explain deterioration.')
        else:
            contrib_beh = contrib[indices]
            names = [features[i] for i in indices]
            # choose all behavioral features whose contribution is negative (drive toward deterioration)
            neg_mask = contrib_beh < 0
            if neg_mask.any():
                bad_features = [names[i] for i, m in enumerate(neg_mask) if m]
            else:
                # fallback: pick the single most negative contributor
                bad_features = [names[int(np.argmin(contrib_beh))]]
            print('Likely contributing feature(s) to deterioration: ' + ', '.join(bad_features))


if __name__ == '__main__':
    main()
