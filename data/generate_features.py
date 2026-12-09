"""Predict one ESMFold structure per unique ungapped HA1 sequence.

Input HA/HI files are selected through VIR3D_DATASET_DIR. Generated PDB and
coordinate tensors stay under data/features/Structures/H3 and are ignored by
git; no predicted structures are distributed with this repository.
"""
import argparse
import hashlib
import os
import tempfile
from models.feature_extractor.structure_model import get_esmfold
from utils.utils import get_args
# from data.data_utils import load_data

import pandas as pd
import numpy as np
import re
from utils.utils import get_important_sites, get_seq_len, letter_to_num, get_gly_sites
def get_file_by_subtype(subtype, data_dir, time_range):
    # Users may point to their local, license-compliant dataset without editing code.
    dataset = os.environ.get('VIR3D_DATASET_DIR', os.path.join(data_dir, 'demo'))
    return ([os.path.join(dataset, 'H3N2_full_NHT_HA_filtered_trim20_4.csv')],
            [os.path.join(dataset, 'H3N2_full_NHT_HI_filtered.csv')])

def load_data(args, get_all_info = False, get_raw_name = False, normalization = True, filter_by_loc = None, filter_by_year_gap = None):
    subtype = args.experiment['subtype']
    time_range = args.data['h3n2_time_range']
    
    # 获取或设置默认的缩放参数
    custom_mean = args.training['optimizer']['custom_mean']
    custom_std = args.training['optimizer']['custom_std']

    # load files
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "raw")
    HA_files, HI_files = get_file_by_subtype(subtype, data_dir, time_range)
    HA_all = [pd.read_csv(f) for f in HA_files]
    HI_all = [pd.read_csv(f) for f in HI_files]
    bad_char_re = re.compile('[BJZX]') # fuzzy amino acid
    clean = lambda s: re.sub(r"[>/]", "", str(s))
    
    # results
    results = []
    ID_seq_dict = {}
    for HA, HI in zip(HA_all, HI_all):
        # exclude fuzzy amino acid
        HA = HA[HA['seq'].astype(str).apply(lambda x: not bad_char_re.search(x))]
        HI.rename(columns={'class': 'label'}, inplace=True)
        HA_dict = {
            row.index: {
                'seq': row.seq,
                'year': row.year,
                'location': None if pd.isna(row.location) else row.location,
                'clean_name': clean(row.name),
                'name': row.name
            }
            for row in HA.itertuples(index=False)
        }

        for row in HI.itertuples(index=False):
            at_index, sr_index = row.at_index, row.sr_index
            if at_index in HA_dict and sr_index in HA_dict:
                at_data = HA_dict[at_index]
                sr_data = HA_dict[sr_index]
                ID_seq_dict.setdefault(at_data['clean_name'], at_data['seq'])
                ID_seq_dict.setdefault(sr_data['clean_name'], sr_data['seq'])
                
                if filter_by_year_gap is not None:
                    if not (abs(at_data['year'] - sr_data['year']) <= filter_by_year_gap and (at_data['year'] >= sr_data['year'])):
                        continue
                        
                results.append((
                    at_data['seq'], sr_data['seq'], 
                    at_data['clean_name'], sr_data['clean_name'],
                    row.label, row.distance,
                    at_data['year'], sr_data['year'],
                    at_data['location'], sr_data['location'],
                    at_data['name'], sr_data['name']
                ))
    (at_seq, sr_seq, 
     at_name, sr_name, 
     label, distance, 
     at_year, sr_year, at_loc, sr_loc, at_raw_name, sr_raw_name) = zip(*results) if results else ([], [], [], [], [], [], [], [])
    # print(len(set(list(at_loc) + list(sr_loc))))
    if get_all_info:
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year), list(at_loc), list(sr_loc))
    if get_raw_name:
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year), list(at_raw_name), list(sr_raw_name))
    if normalization:
        distance = np.array(distance, dtype=float)
        distance_scaled = (distance - custom_mean) / custom_std
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance_scaled),
        list(at_year), list(sr_year)
        )
    return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year)
    )


def build_sequence_cache(name_seq):
    """Map stable sequence hashes to ungapped sequences and virus names."""
    sequences = {}
    aliases = {}
    for name, aligned_sequence in name_seq.items():
        sequence = str(aligned_sequence).strip().upper().replace('-', '')
        sequence_id = hashlib.sha256(sequence.encode('utf-8')).hexdigest()
        sequences.setdefault(sequence_id, sequence)
        aliases.setdefault(sequence_id, []).append(name)
    return sequences, aliases


def generate_structures(name_seq, output_dir):
    sequences, aliases = build_sequence_cache(name_seq)
    os.makedirs(output_dir, exist_ok=True)
    missing = {
        sequence_id: sequence for sequence_id, sequence in sequences.items()
        if not (os.path.isfile(os.path.join(output_dir, f'{sequence_id}.pdb'))
                and os.path.isfile(os.path.join(output_dir, f'{sequence_id}.tensor')))
    }
    print(f'HA病毒数={len(name_seq)}, 唯一去gap序列数={len(sequences)}, 已缓存={len(sequences)-len(missing)}, 待预测={len(missing)}')
    if missing:
        with tempfile.TemporaryDirectory(prefix='vir3d_esmfold_') as temp_dir:
            fasta_path = os.path.join(temp_dir, 'unique_ha1.fasta')
            with open(fasta_path, 'w', encoding='utf-8') as fasta:
                for sequence_id, sequence in missing.items():
                    fasta.write(f'>{sequence_id}\n{sequence}\n')
            get_esmfold(fasta_path, missing, output_dir)
    absent = [sequence_id for sequence_id in sequences
              if not (os.path.isfile(os.path.join(output_dir, f'{sequence_id}.pdb'))
                      and os.path.isfile(os.path.join(output_dir, f'{sequence_id}.tensor')))]
    if absent:
        raise RuntimeError(f'ESMFold output missing for {len(absent)} sequences: {absent[:5]}')
    print(f'结构缓存完成；共享结构的不同病毒示例={[(names[:3], sid) for sid, names in aliases.items() if len(names) > 1][:5]}')


def main():
    parser = argparse.ArgumentParser(description='Generate Vir3D ESMFold features for the configured HA/HI dataset.')
    parser.add_argument('--config', default='H3N2-backtest.yaml', help='YAML file under configs/')
    args = parser.parse_args()
    config = get_args(args.config)
    if config.experiment['subtype'] != 'H3N2':
        raise ValueError('This release currently supports H3N2 only.')
    _, _, _, _, name_seq, _, _, _, _ = load_data(config, normalization=False)
    output_dir = os.environ.get(
        'VIR3D_STRUCTURE_DIR', os.path.join(os.path.dirname(__file__), 'features', 'Structures', 'H3')
    )
    generate_structures(name_seq, output_dir)


if __name__ == '__main__':
    main()
