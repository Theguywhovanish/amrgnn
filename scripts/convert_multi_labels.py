import pandas as pd
import os

DATA_MAP = os.path.join('Dataset', 'Dataset', 'data_map.csv')

# CLSI Resistance breakpoints (µg/mL)
ANTIBIOTICS = {
    'ceftriaxone': 4.0,
    'meropenem': 4.0,
    'gentamicin': 16.0
}

def mic_to_binary(mic, bp):
    if pd.isna(mic): return None
    if isinstance(mic, str):
        mic_clean = mic.replace('>', '').replace('<', '').replace('=', '').strip()
    else:
        mic_clean = str(mic)
    try: val = float(mic_clean)
    except ValueError: return None
    return int(val >= bp)

def main():
    df = pd.read_csv(DATA_MAP)
    for abx, bp in ANTIBIOTICS.items():
        print(f"Processing {abx}...")
        sub = df[df['Antibiotic'].str.lower() == abx].copy()
        sub['RS'] = sub['Actual MIC'].apply(lambda x: mic_to_binary(x, bp))
        sub = sub.dropna(subset=['RS'])
        labels = sub.groupby('PATRIC ID')['RS'].first().reset_index()
        labels = labels.rename(columns={'PATRIC ID': 'id', 'RS': abx})
        out_file = os.path.join('data', 'kpn', f'ast_labels_{abx}.csv')
        labels.to_csv(out_file, index=False)
        print(f'Saved {len(labels)} labels -> {out_file}')

if __name__ == '__main__': main()
