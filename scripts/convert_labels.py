import pandas as pd, os
DATA_MAP = os.path.join('Dataset', 'Dataset', 'data_map.csv')
OUTPUT_LABELS = os.path.join('data', 'kpn', 'ast_labels.csv')
BREAKPOINT = 1.0

def mic_to_binary(mic):
    if pd.isna(mic):
        return None
    if isinstance(mic, str):
        mic_clean = mic.replace('>', '').replace('<', '').replace('=', '').strip()
    else:
        mic_clean = str(mic)
    try:
        val = float(mic_clean)
    except ValueError:
        return None
    return int(val >= BREAKPOINT)

def main():
    df = pd.read_csv(DATA_MAP)
    cip = df[df['Antibiotic'].str.lower() == 'ciprofloxacin']
    if cip.empty:
        print('No Ciprofloxacin rows found')
        return
    cip['RS'] = cip['Actual MIC'].apply(mic_to_binary)
    cip = cip.dropna(subset=['RS'])
    labels = cip.groupby('PATRIC ID')['RS'].first().reset_index()
    labels = labels.rename(columns={'PATRIC ID': 'id', 'RS': 'ciprofloxacin'})
    os.makedirs(os.path.dirname(OUTPUT_LABELS), exist_ok=True)
    labels.to_csv(OUTPUT_LABELS, index=False)
    print('Created', len(labels), 'labels ->', OUTPUT_LABELS)

if __name__ == '__main__':
    main()
