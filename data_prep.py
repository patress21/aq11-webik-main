import os
import numpy as np
import pandas as pd

FEATURES = ['sex', 'age', 'gamma_GTP', 'hemoglobin', 'triglyceride', 'SMK_stat_type_cd']
TARGET = 'DRK_YN'


def discretize_dataframe(df):
    """Vektorizovane prevedie číselné stĺpce celého DataFramu na diskrétne kategórie."""
    out = pd.DataFrame(index=df.index)

    # Pohlavie
    sex_clean = df['sex'].astype(str).str.strip().str.lower()
    out['sex'] = np.where(sex_clean.isin(['male', 'm', 'muz']), 'Muz', 'Zena')

    # Vek: < 35 ('mlady'), 35..54 ('stredny'), >= 55 ('starsi')
    out['age'] = pd.cut(
        df['age'],
        bins=[-np.inf, 35, 55, np.inf],
        labels=['mlady', 'stredny', 'starsi'],
        right=False
    ).astype(str)

    # gamma_GTP: <= 30 ('normalna'), 30..60 ('zvysena'), > 60 ('vysoka')
    out['gamma_GTP'] = pd.cut(
        df['gamma_GTP'],
        bins=[-np.inf, 30, 60, np.inf],
        labels=['normalna', 'zvysena', 'vysoka'],
        right=True
    ).astype(str)

    # Hemoglobín: < 13.0 ('nizky'), 13.0..15.5 ('normalny'), > 15.5 ('vysoky')
    out['hemoglobin'] = np.select(
        [df['hemoglobin'] < 13.0, df['hemoglobin'] <= 15.5],
        ['nizky', 'normalny'],
        default='vysoky'
    )

    # Triglyceridy: < 150 ('normalne'), 150..200 ('hranicne'), > 200 ('vysoke')
    out['triglyceride'] = np.select(
        [df['triglyceride'] < 150, df['triglyceride'] <= 200],
        ['normalne', 'hranicne'],
        default='vysoke'
    )

    # Fajčenie
    smk_map = {1: 'nefajciar', 2: 'byvaly_fajciar', 3: 'fajciar'}
    out['SMK_stat_type_cd'] = (
        pd.to_numeric(df['SMK_stat_type_cd'], errors='coerce')
        .fillna(1)
        .astype(int)
        .map(smk_map)
        .fillna('nefajciar')
    )

    return out


def discretize_patient(sex, age, gamma_gtp, hemoglobin, triglyceride, smk_code):
    """Prevedie číselné hodnoty jedného pacienta na diskrétne kategórie."""
    single_df = pd.DataFrame([{
        'sex': sex,
        'age': age,
        'gamma_GTP': gamma_gtp,
        'hemoglobin': hemoglobin,
        'triglyceride': triglyceride,
        'SMK_stat_type_cd': smk_code
    }])
    return discretize_dataframe(single_df).iloc[0].to_dict()


def generate_fallback_dataset(n_samples=1000, seed=42):
    """Vytvorí ukážkový dataset, ak používateľ ešte nestiahol súbor z Kaggle."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        sex = rng.choice(['Male', 'Female'])
        age = int(rng.integers(20, 75))
        smk = int(rng.choice([1, 2, 3], p=[0.5, 0.2, 0.3]))
        drink_prob = 0.25
        if sex == 'Male':
            drink_prob += 0.20
        if age < 45:
            drink_prob += 0.15
        if smk == 3:
            drink_prob += 0.25
        drk = 'Y' if rng.random() < min(drink_prob, 0.92) else 'N'

        gamma_gtp = float(rng.normal(58 if drk == 'Y' else 24, 20))
        gamma_gtp = max(8.0, gamma_gtp)
        hb = float(rng.normal(15.2 if sex == 'Male' else 13.0, 1.1))
        tg = float(rng.normal(175 if drk == 'Y' else 115, 50))
        tg = max(40.0, tg)

        rows.append({
            'sex': sex, 'age': age, 'gamma_GTP': gamma_gtp,
            'hemoglobin': hb, 'triglyceride': tg,
            'SMK_stat_type_cd': smk, 'DRK_YN': drk
        })
    return pd.DataFrame(rows)


def prepare_data(csv_path='data/smoking_driking_dataset_Ver01.csv', sample_size=None, seed=42):
    """Načíta dáta, vektorizovane ich diskretizuje, odstráni rozpory a rozdelí na train/test."""
    if os.path.exists(csv_path):
        print(f"[INFO] Načítavam Kaggle dataset: {csv_path}")
        df = pd.read_csv(csv_path, usecols=FEATURES + [TARGET])
        df = df.dropna()

        if sample_size is not None:
            half = sample_size // 2
            df_y = df[df[TARGET] == 'Y'].sample(n=min(half, len(df[df[TARGET] == 'Y'])), random_state=seed)
            df_n = df[df[TARGET] == 'N'].sample(n=min(half, len(df[df[TARGET] == 'N'])), random_state=seed)
            df = pd.concat([df_y, df_n]).sample(frac=1, random_state=seed).reset_index(drop=True)
        else:
            df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    else:
        print(f"[UPOZORNENIE] Súbor '{csv_path}' sa nenašiel. Používam generovanú ukážkovú vzorku.")
        df = generate_fallback_dataset(n_samples=sample_size or 1000, seed=seed)

    df_disc = discretize_dataframe(df)
    df_disc[TARGET] = df[TARGET].astype(str).str.strip().values

    # Rozdelenie 80 % train / 20 % test ešte PRED čistením rozporov
    df_disc = df_disc.sample(frac=1, random_state=seed).reset_index(drop=True)
    split_idx = int(len(df_disc) * 0.8)
    train_raw = df_disc.iloc[:split_idx].copy()
    test_df = df_disc.iloc[split_idx:].copy()

    # Odstránenie rozporných príkladov (väčšinová trieda)
    counts = train_raw.groupby(FEATURES + [TARGET]).size().reset_index(name='cnt')
    train_clean = (
        counts.sort_values('cnt', ascending=False)
        .drop_duplicates(subset=FEATURES)
        .drop(columns=['cnt'])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )

    train_clean.to_csv('data/train_data.csv', index=False)
    test_df.to_csv('data/test_data.csv', index=False)

    print(f"[INFO] Trénovacia množina (unikátne bez rozporov): {len(train_clean)} záznamov")
    print(f"[INFO] Testovacia množina: {len(test_df)} záznamov")
    return train_clean, test_df