import random
import os 
import numpy as np
import torch
import yaml
from argparse import Namespace
import pandas as pd

letter_to_num = {'C': 4, 'D': 3, 'S': 15, 'Q': 5, 'K': 11, 'I': 9,
                    'P': 14, 'T': 16, 'F': 13, 'A': 0, 'G': 7, 'H': 8,
                    'E': 6, 'L': 10, 'R': 1, 'W': 17, 'V': 19, 
                    'N': 2, 'Y': 18, 'M': 12, '-': 100}
N_token = letter_to_num['N']
P_token = letter_to_num['P']
S_token = letter_to_num['S']
T_token = letter_to_num['T']

site_categories = {
    'im_sites' : 1,
    'epitopes_A' : 2,
    'epitopes_B' : 3,
    'epitopes_E' : 4,
    'epitopes_C' : 5,
    'epitopes_D' : 6,
    'loop_130' : 7,
    'helix_190' : 8,
    'loop_220' : 9,
}

def get_args(file_name = 'default.yaml'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(current_dir, '..', 'configs', file_name)
    with open(yaml_path, "r") as f:
        yaml_config = yaml.safe_load(f)
    args = Namespace(**yaml_config)
    return args

def save_config_snapshot(args, output_dir):
    """Save the original experiment settings beside an experiment's outputs."""
    os.makedirs(output_dir, exist_ok=True)
    config_keys = ('experiment', 'data', 'model', 'training', 'validation', 'system', 'downstream')
    config = {key: getattr(args, key) for key in config_keys if hasattr(args, key)}
    with open(os.path.join(output_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

def Seed_everything(seed=42):
    """
    define the random Seed
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    
def get_important_sites(subtype):
    # print(subtype)

    # 1.受体结合位点
    # 基于H3的受体结合位点
    loop_130 = np.array(range(133, 138))
    helix_190 = np.array(range(189, 198))
    loop_220 = np.array(range(220, 228))
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. 五个抗原表位
    antigenic_epitopes_one = np.array(range(121, 146)) # A
    antigenic_epitopes_two = np.array(list(range(150, 160)) + list(range(185, 198))) # B
    antigenic_epitopes_three = np.array(list(range(61, 65)) + list(range(77, 94)) + list(range(259, 265))) # E
    antigenic_epitopes_four = np.array(list(range(272, 280)) + list(range(43, 54))) # C
    antigenic_epitopes_five = np.array(range(200, 219)) # D

    # 3. 重要位点
    if subtype == 'H3N2':
        im_site = np.array([144, 154, 155, 157, 158, 188, 192])

    sites = {
        # 'im_site': (im_site, site_categories['im_sites']),
        'antigenic_epitopes_one': (antigenic_epitopes_one, site_categories['epitopes_A']),
        'antigenic_epitopes_two': (antigenic_epitopes_two, site_categories['epitopes_B']),
        'antigenic_epitopes_three': (antigenic_epitopes_three, site_categories['epitopes_E']),
        'antigenic_epitopes_four': (antigenic_epitopes_four, site_categories['epitopes_C']),
        'antigenic_epitopes_five': (antigenic_epitopes_five, site_categories['epitopes_D']),
        'loop_130': (loop_130, site_categories['loop_130']),
        'helix_190': (helix_190, site_categories['helix_190']),
        'loop_220': (loop_220, site_categories['loop_220']),
    }

    site_to_label = {}
    for site_name, (site_array, label) in sites.items():
        for s in site_array:
            # 若该位点之前未赋值，或现标签更小则更新
            if s not in site_to_label or label < site_to_label[s]:
                site_to_label[s] = label
    
    from collections import defaultdict
    site_to_labels = defaultdict(set)
    for site_name, (site_array, label) in sites.items():
        for s in site_array:
            site_to_labels[int(s)].add(label)
    
    # 最终的位点索引和标签
    sorted_sites = sorted(site_to_label.items())
    unique_sites = np.array([s for s, _ in sorted_sites], dtype=int)
    site_labels = np.array([label for _, label in sorted_sites], dtype=int)
    if subtype == 'H3N2':
        retained = (unique_sites >= 20) & (unique_sites < 324)
        unique_sites = unique_sites[retained] - 20
        site_labels = site_labels[retained]

    return unique_sites, site_labels

# get important sites list
def get_important_sites_with_multilabel(subtype):
    # print(subtype)

    # 1.受体结合位点
    # 基于H3的受体结合位点
    loop_130 = np.array(range(133, 138))
    helix_190 = np.array(range(189, 198))
    loop_220 = np.array(range(220, 228))
    current_dir = os.path.dirname(os.path.abspath(__file__))
    

    # 2. 五个抗原表位
    antigenic_epitopes_one = np.array(range(121, 146)) # A
    antigenic_epitopes_two = np.array(list(range(150, 160)) + list(range(185, 198))) # B
    antigenic_epitopes_three = np.array(list(range(61, 65)) + list(range(77, 94)) + list(range(259, 265))) # E
    antigenic_epitopes_four = np.array(list(range(272, 280)) + list(range(43, 54))) # C
    antigenic_epitopes_five = np.array(range(200, 219)) # D

    # 3. 重要位点
    if subtype == 'H3N2':
        im_site = np.array([144, 154, 155, 157, 158, 188, 192])
    sites = {
        # 'im_site': (im_site, site_categories['im_sites']),
        'antigenic_epitopes_one': (antigenic_epitopes_one, site_categories['epitopes_A']),
        'antigenic_epitopes_two': (antigenic_epitopes_two, site_categories['epitopes_B']),
        'antigenic_epitopes_three': (antigenic_epitopes_three, site_categories['epitopes_E']),
        'antigenic_epitopes_four': (antigenic_epitopes_four, site_categories['epitopes_C']),
        'antigenic_epitopes_five': (antigenic_epitopes_five, site_categories['epitopes_D']),
        'loop_130': (loop_130, site_categories['loop_130']),
        'helix_190': (helix_190, site_categories['helix_190']),
        'loop_220': (loop_220, site_categories['loop_220']),
    }

    from collections import defaultdict
    site_to_labels = defaultdict(set)
    for site_name, (site_array, label) in sites.items():
        for s in site_array:
            site_to_labels[int(s)].add(label)

    if subtype == 'H3N2':
        site_to_labels = {site - 20: labels for site, labels in site_to_labels.items()
                          if 20 <= site < 324}
    return site_to_labels

def get_seq_len(subtype):
    if subtype == 'H3N2':
        return 304

def get_gly_sites(seq_feature):
    seq = np.array(seq_feature)
    # 在真实残基序列上检测，再映射回对齐序列的位置。
    residue_positions = np.flatnonzero(seq != letter_to_num['-'])
    seq = seq[residue_positions]
    # 构造 3-mers: N-X-S/T
    aa1 = seq[:-2]
    aa2 = seq[1:-1]
    aa3 = seq[2:]

    cond = (aa1 == N_token) & (aa2 != P_token) & np.isin(aa3, [S_token, T_token])
    return residue_positions[np.flatnonzero(cond)]

def h3_original_to_trimmed_positions(positions):
    """将原始 H3 的 1-based 位点映射到裁剪后的 1-based 位点。"""
    return [int(position) - 20 for position in positions if 20 < int(position) <= 324]
