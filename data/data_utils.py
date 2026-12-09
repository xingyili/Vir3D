import csv
import json
import os
import re
from collections import Counter, defaultdict
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.utils.data as data
import torch_geometric
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from utils.utils import get_important_sites, get_seq_len, letter_to_num, get_gly_sites

def custom_mean(x):
    return np.mean(x)

def custom_std(x):
    return np.std(x)

def custom_max(x):
    return np.max(x)

def custom_min(x):
    return np.min(x)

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

def load_feature(subtype, name_seq, Xs, seq_features, gly_sites=None):
    """Load locally predicted ESMFold features, sharing files for identical sequences."""
    from hashlib import sha256

    structure_dir = os.environ.get(
        'VIR3D_STRUCTURE_DIR',
        os.path.join(os.path.dirname(__file__), 'features', 'Structures', 'H3'),
    )
    gly_sites = {} if gly_sites is None else gly_sites
    structures = {}
    missing = []
    for virus_name, aligned_sequence in name_seq.items():
        sequence = str(aligned_sequence).strip().upper()
        ungapped = sequence.replace('-', '')
        sequence_id = sha256(ungapped.encode('utf-8')).hexdigest()
        tensor_path = os.path.join(structure_dir, f'{sequence_id}.tensor')
        if not os.path.isfile(tensor_path):
            missing.append((virus_name, tensor_path))
            continue
        if sequence_id not in structures:
            coords = torch.load(tensor_path, map_location='cpu')
            if not isinstance(coords, torch.Tensor) or coords.ndim != 3 or coords.shape[1:] != (5, 3):
                raise ValueError(f'Unexpected ESMFold tensor for {virus_name}: {getattr(coords, "shape", None)}')
            if coords.shape[0] != len(ungapped):
                raise ValueError(f'Sequence/structure length mismatch for {virus_name}: {len(ungapped)} vs {len(coords)}')
            structures[sequence_id] = coords
        seq_feature = torch.tensor([letter_to_num[aa] for aa in sequence], dtype=torch.long)
        aligned_coords = torch.zeros((len(sequence), 5, 3), dtype=structures[sequence_id].dtype)
        aligned_coords[seq_feature != letter_to_num['-']] = structures[sequence_id]
        Xs[virus_name] = aligned_coords
        seq_features[virus_name] = seq_feature
        gly_sites[virus_name] = get_gly_sites(seq_feature)
    if missing:
        examples = '\n'.join(f'  {name}: {path}' for name, path in missing[:10])
        raise FileNotFoundError(f'Missing {len(missing)} predicted structure tensors. Run `python -m data.generate_features` first.\n{examples}')
    print(f'结构特征加载: 病毒数={len(name_seq)}, 唯一序列数={len(structures)}, 缺失=0')
    return Xs, seq_features, gly_sites

def get_cv_dataloader(args):
    # 加载并统计数据
    subtype = args.experiment['subtype']
    at_seq, sr_seq, at_name, sr_name, name_seq, label, distance, at_year, sr_year = load_data(args)
    distance_np = np.array(distance)
    print(f"正样本个数:{np.sum(distance_np >= 2.0)}；负样本个数:{np.sum(distance_np < 2.0)}")

    # load X and seq feature
    Xs, seq_features, gly_sites = load_feature(subtype, name_seq, {}, {})

    batch_size = args.training['batch_size']['cross_val']
    cv_num = args.validation['cvs']
    fold_num = args.validation['folds']
    
    # 构建交叉验证数据集
    radius = args.model['radius']
    train_loader_list = [[] for _ in range(cv_num)]
    val_loader_list = [[] for _ in range(cv_num)]
    test_loader_list = [[] for _ in range(cv_num)]
    unique_antigens = np.array(list(dict.fromkeys(at_name)))
    at_name_array = np.asarray(at_name)

    for cv in range(0, cv_num):
        kf = KFold(n_splits=fold_num, random_state=cv, shuffle=True)
        test_counts = np.zeros(len(at_name), dtype=int)
        for fold, (train_val_ids, test_ids) in enumerate(kf.split(unique_antigens)):
            train_ids, val_ids = train_test_split(
                unique_antigens[train_val_ids], test_size=1/(fold_num - 1), random_state=cv
            )
            train_idx = np.flatnonzero(np.isin(at_name_array, train_ids))
            val_idx = np.flatnonzero(np.isin(at_name_array, val_ids))
            test_idx = np.flatnonzero(np.isin(at_name_array, unique_antigens[test_ids]))
            test_counts[test_idx] += 1
            train_antigens, val_antigens, test_antigens = map(
                set, (at_name_array[train_idx], at_name_array[val_idx], at_name_array[test_idx])
            )
            assert train_antigens.isdisjoint(test_antigens)
            assert train_antigens.isdisjoint(val_antigens)
            assert val_antigens.isdisjoint(test_antigens)
            assert len(train_idx) + len(val_idx) + len(test_idx) == len(at_name)
            train_at_name = [at_name[i] for i in train_idx]
            train_sr_name = [sr_name[i] for i in train_idx]
            train_label = [distance[i] for i in train_idx]

            for split_name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
                positives = sum(label[i] == 1 for i in indices)
                negatives = sum(label[i] == 0 for i in indices)
                other = len(indices) - positives - negatives
                total = len(indices)
                print(f"CV {cv + 1} fold {fold + 1} {split_name}: "
                      f"Antigen={len(set(at_name_array[indices]))}, 配对={len(indices)}, "
                      f"正={positives}/{total} ({positives / total if total else 0:.2%}), "
                      f"负={negatives}/{total} ({negatives / total if total else 0:.2%}), 其他标签={other}")
            actual_train_antigens = set(train_at_name)
            reference_overlap = len(test_antigens & set(train_sr_name))
            train_sequences = {name_seq[name] for name in actual_train_antigens if name in name_seq}
            sequence_overlap = sum(name in name_seq and name_seq[name] in train_sequences for name in test_antigens)
            print(f"CV {cv + 1} fold {fold + 1}: 测试 Antigen 出现在训练参考病毒中="
                  f"{reference_overlap}/{len(test_antigens)} ({reference_overlap / len(test_antigens):.2%}); "
                  f"与训练 Antigen 的 seq 字段完全相同="
                  f"{sequence_overlap}/{len(test_antigens)} ({sequence_overlap / len(test_antigens):.2%}) "
                  f"（seq 字段未单独标注 HA1）")

            # if cv_ha_coverage_ratio == 1 and cv_instance_ratio == 1:
            #     print("正常划分数据")
            # else:
            #     print("鲁棒性实验，划分数据")
            #     train_at_name, val_at_name, train_sr_name, val_sr_name, train_label, val_label = train_test_split(train_val_at_name, train_val_sr_name, train_val_label, test_size=1/(fold_num - 1), random_state=cv)
            
            train_dataset = ProteinGraphDataset(train_at_name, train_sr_name, name_seq, train_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            worker_count = args.system['num_workers']
            loader_options = dict(batch_size=batch_size, shuffle=False, drop_last=False,
                                  collate_fn=collate_fn, pin_memory=True, num_workers=worker_count)
            if worker_count > 0:
                loader_options['prefetch_factor'] = 2
            train_dataloader = DataLoader(train_dataset, **loader_options)
            train_loader_list[cv].append(train_dataloader)
            
            val_at_name = [at_name[i] for i in val_idx]
            val_sr_name = [sr_name[i] for i in val_idx]
            val_label = [distance[i] for i in val_idx]
            val_dataset = ProteinGraphDataset(val_at_name, val_sr_name, name_seq, val_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            val_dataloader = DataLoader(val_dataset, **loader_options)
            val_loader_list[cv].append(val_dataloader)

            test_at_name = [at_name[i] for i in test_idx]
            test_sr_name = [sr_name[i] for i in test_idx]
            test_label = [distance[i] for i in test_idx]
            test_dataset = ProteinGraphDataset(test_at_name, test_sr_name, name_seq, test_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            test_dataloader = DataLoader(test_dataset, **loader_options)
            test_loader_list[cv].append(test_dataloader)
        assert np.all(test_counts == 1), "每次交叉验证的每条 HI 记录必须恰好测试一次"
            
    return train_loader_list, val_loader_list, test_loader_list

def load_backtest_dates(at_name, sr_name):
    """从 FASTA 精确关联 metadata，再按 match.py 的病毒三元组关联 HA。"""
    from data.match import ReTool

    folder = os.environ.get('VIR3D_DATASET_DIR', os.path.join(os.path.dirname(__file__), 'raw', 'demo'))
    fasta_path = os.path.join(folder, 'all_years_filtered_trim20_4.fasta')
    print(f'日期匹配 FASTA: {fasta_path}')
    fasta_counts = Counter()
    with open(fasta_path, encoding='utf-8-sig') as f:
        for line in f:
            if line.startswith('>'):
                fasta_counts[line[1:].strip()] += 1
    metadata_path = os.path.join(folder, 'metadata-full.csv')
    with open(metadata_path, encoding='utf-8-sig', newline='') as f:
        metadata = list(csv.DictReader(f))
    header_counts = Counter(row['header'] for row in metadata)
    print(f'FASTA header 总数={sum(fasta_counts.values())}, 重复 header 数={sum(n > 1 for n in fasta_counts.values())}; '
          f'metadata 记录数={len(metadata)}, 重复 header 数={sum(n > 1 for n in header_counts.values())}')
    parser = ReTool()
    def virus_key(name):
        return tuple(parser.get_virus_info(name, i) for i in (1, 2, 3))

    candidates = defaultdict(list)
    metadata_counts = Counter()
    for row in metadata:
        header = row['header']
        if header not in fasta_counts:
            metadata_counts['FASTA缺失'] += 1
            continue
        parts = header.split('|')
        virus = parts[1] if len(parts) > 1 and parts[0].startswith('EPI_ISL_') else parts[0]
        try:
            key = virus_key(virus)
        except Exception:
            metadata_counts['病毒名称无法解析'] += 1
            continue
        value = row['Collection_Date'].strip()
        if not value:
            parsed, status = None, '日期缺失'
        elif re.fullmatch(r'\d{4}-\d{2}', value):
            try:
                parsed, status = date.fromisoformat(value + '-01'), '年月日期按当月1日'
            except ValueError:
                parsed, status = None, '日期格式异常'
        elif not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            parsed, status = None, '日期格式异常'
        else:
            try:
                parsed, status = date.fromisoformat(value), '完整日期'
            except ValueError:
                parsed, status = None, '日期格式异常'
        candidates[key].append((parsed, status, virus, value))
        metadata_counts[status] += 1
    for status in ('完整日期', '年月日期按当月1日', '日期缺失', '日期格式异常', '病毒名称无法解析', 'FASTA缺失'):
        print(f'metadata {status}: {metadata_counts[status]}')

    ha = pd.read_csv(os.path.join(folder, 'H3N2_full_NHT_HA_filtered_trim20_4.csv'))
    required = set(at_name) | set(sr_name)
    dates, problems, multi = {}, defaultdict(list), []
    for row in ha.itertuples(index=False):
        clean_name = re.sub(r'[>/]', '', str(row.name))
        if clean_name not in required:
            continue
        if int(row.year) < 2011:
            continue
        try:
            key = virus_key(row.name)
        except Exception:
            problems['HA名称无法解析'].append(row.name)
            continue
        matches = candidates.get(key, [])
        if not matches:
            problems['未匹配'].append(row.name)
            continue
        if len(matches) > 1:
            multi.append((row.name, len(matches)))
        valid_matches = [match for match in matches if match[0] is not None]
        if not valid_matches:
            for status in set(match[1] for match in matches):
                problems[status].append((row.name, [(m[2], m[3]) for m in matches[:3]]))
            continue
        # For 1:n metadata matches, use the earliest valid collection date.
        earliest = min(match[0] for match in valid_matches)
        if clean_name in dates and dates[clean_name] != earliest:
            raise ValueError(f'清理后病毒名冲突: {clean_name}')
        dates[clean_name] = earliest
    missing_ha = required - set(dates) - {re.sub(r'[>/]', '', str(row.name)) for row in ha.itertuples(index=False)}
    if missing_ha:
        problems['HA记录缺失'].extend(sorted(missing_ha))
    years = {re.sub(r'[>/]', '', str(row.name)): int(row.year) for row in ha.itertuples(index=False)
             if re.sub(r'[>/]', '', str(row.name)) in required}
    missing_recent = [name for name in required if years.get(name, 2011) >= 2011 and name not in dates]
    missing_historical = [name for name in required if years.get(name, 2011) < 2011 and name not in dates]
    print(f'日期匹配: 病毒总数={len(required)}, 有年月日={len(dates)}, '
          f'2011年及以后缺少日期={len(missing_recent)}, 2011年前无需日期={len(missing_historical)}, '
          f'一对多={len(multi)}; 一对多示例={multi[:5]}')
    for reason in ('未匹配', 'HA名称无法解析', 'HA记录缺失', '日期缺失', '日期格式异常'):
        examples = problems[reason]
        print(f'  {reason}: {len(examples)}, 示例={examples[:5]}')
    return dates

def build_backtest_season_splits(at_name, sr_name, raw_labels, dates, end_year, at_year, sr_year):
    """记录索引基于 load_data 返回的配对顺序，不按病毒或结构合并。"""
    splits = []
    unavailable = sum((a not in dates and ay >= 2011) or (s not in dates and sy >= 2011)
                      for a, s, ay, sy in zip(at_name, sr_name, at_year, sr_year))
    print(f'因2011年及以后病毒日期不可用而排除的 HI 配对数={unavailable}/{len(at_name)}')
    def before_start(name, year, start):
        return year < 2011 or (name in dates and dates[name] < start)

    for year in range(2012, end_year + 1):
        for hemisphere in ('NH', 'SH'):
            start = date(year - 1, 9, 1) if hemisphere == 'NH' else date(year, 2, 1)
            end = date(year, 2, 1) if hemisphere == 'NH' else date(year, 9, 1)
            history, test = [], []
            for i, (a, s) in enumerate(zip(at_name, sr_name)):
                ad, sd = dates.get(a), dates.get(s)
                ay, sy = at_year[i], sr_year[i]
                if (ad is None and ay >= 2011) or (sd is None and sy >= 2011):
                    continue
                antigen_before = before_start(a, ay, start)
                serum_before = before_start(s, sy, start)
                if antigen_before and serum_before:
                    history.append(i)
                elif ay >= 2011 and ad is not None and start <= ad < end and serum_before:
                    test.append(i)
            train, val = train_test_split(history, test_size=0.2, random_state=42) if len(history) >= 2 else ([], [])
            assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
            assert all(before_start(at_name[i], at_year[i], start) and before_start(sr_name[i], sr_year[i], start)
                       for i in list(train) + list(val))
            assert all(at_year[i] >= 2011 and start <= dates[at_name[i]] < end and
                       before_start(sr_name[i], sr_year[i], start) for i in test)
            reason = None if len(history) >= 2 and test else (f'历史配对不足2条（{len(history)}条）' if len(history) < 2 else '无符合条件的测试配对')
            window = {'label': f'{year}_{hemisphere}', 'start': start.isoformat(), 'end_exclusive': end.isoformat(),
                      'train': list(train), 'val': list(val), 'test': test, 'skip_reason': reason}
            print(f"季节 {window['label']} [{start}, {end}):" + (f' 跳过: {reason}' if reason else ''))
            for split_name in ('train', 'val', 'test'):
                indices = window[split_name]
                positive = sum(raw_labels[i] == 1 for i in indices)
                negative = sum(raw_labels[i] == 0 for i in indices)
                n = len(indices)
                print(f'  {split_name}: 配对={n}, Antigen={len({at_name[i] for i in indices})}, '
                      f'正={positive}/{n} ({positive / n if n else 0:.2%}), '
                      f'负={negative}/{n} ({negative / n if n else 0:.2%}), 其他={n-positive-negative}')
            splits.append(window)
    return splits

def get_backtest_dataloader(args):
    subtype = args.experiment['subtype']
    at_seq, sr_seq, at_name, sr_name, name_seq, label, distance, at_year, sr_year = load_data(args)
    distance_np = np.array(distance)
    print(f"正样本个数:{np.sum(distance_np >= 2.0)}；负样本个数:{np.sum(distance_np < 2.0)}")

    if subtype == 'H3N2':
        dates = load_backtest_dates(at_name, sr_name)
        missing = sorted({name for names, years in ((at_name, at_year), (sr_name, sr_year))
                          for name, year in zip(names, years) if year >= 2011 and name not in dates})
        if missing:
            save_folder = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'backtest_splits')
            if args.experiment.get('output_tag'):
                save_folder = os.path.join(save_folder, args.experiment['output_tag'])
            os.makedirs(save_folder, exist_ok=True)
            split_path = os.path.join(save_folder, f'H3N2_{args.data["h3n2_time_range"]}_seasons.json')
            with open(split_path, 'w', encoding='utf-8') as f:
                json.dump({'status': 'invalid_missing_dates', 'missing_virus_names': missing,
                           'windows': []}, f, ensure_ascii=False)
            raise ValueError(f'2011年及以后病毒缺少有效采样日期，无法严格划分回顾性测试: {missing}')
        splits = build_backtest_season_splits(at_name, sr_name, label, dates, int(max(at_year)), at_year, sr_year)
        # 保存所有窗口，包括无法执行的窗口；索引对应 load_data 的配对顺序。
        import hashlib
        pairs = list(zip(at_name, sr_name, label, distance))
        digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode('utf-8')).hexdigest()
        save_folder = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'backtest_splits')
        if args.experiment.get('output_tag'):
            save_folder = os.path.join(save_folder, args.experiment['output_tag'])
        os.makedirs(save_folder, exist_ok=True)
        split_path = os.path.join(save_folder, f'H3N2_{args.data["h3n2_time_range"]}_seasons.json')
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump({'pair_index_basis': 'load_data output order', 'pair_count': len(pairs),
                       'pair_sha256': digest, 'validation_test_size': 0.2, 'random_state': 42,
                       'windows': splits}, f, ensure_ascii=False)
        print(f'季节窗口及配对索引已保存: {split_path}')
        runnable = [window for window in splits if window['skip_reason'] is None]
        if not runnable:
            raise ValueError('2012 至最新年份没有可执行的季节窗口；请检查日期匹配统计')
        needed = {name for window in runnable for split in ('train', 'val', 'test')
                  for i in window[split] for name in (at_name[i], sr_name[i])}
        Xs, seq_features, gly_sites = load_feature(subtype, {name: name_seq[name] for name in needed}, {}, {})
        train_loaders, val_loaders, test_loaders = [], [], []
        for window in runnable:
            for split, loaders in (('train', train_loaders), ('val', val_loaders), ('test', test_loaders)):
                indices = window[split]
                ats = [at_name[i] for i in indices]
                srs = [sr_name[i] for i in indices]
                values = [distance[i] for i in indices]
                dataset = ProteinGraphDataset(ats, srs, name_seq, values, Xs, seq_features, gly_sites,
                                              get_important_sites(subtype), radius=args.model['radius'])
                worker_count = args.system['num_workers']
                loader_options = dict(batch_size=args.training['batch_size']['backtest'], shuffle=False,
                                      drop_last=False, collate_fn=collate_fn, num_workers=worker_count)
                if worker_count > 0:
                    loader_options['prefetch_factor'] = 2
                loaders.append(DataLoader(dataset, **loader_options))
        season_labels = [window['label'] for window in runnable]
        return train_loaders, val_loaders, test_loaders, season_labels
    raise ValueError(f'Seasonal retrospective testing in this release is H3N2-only; got subtype={subtype!r}.')

def merge_sites_labels(gly_site, important_sites, important_labels):
    all_sites = np.concatenate([important_sites, gly_site])
    all_labels = np.concatenate([important_labels, np.ones_like(gly_site)])
    sort_idx = np.argsort(all_sites, kind='stable')
    sorted_sites = all_sites[sort_idx]
    sorted_labels = all_labels[sort_idx]
    unique_sites, first_indices = np.unique(sorted_sites, return_index=True)
    if not len(unique_sites):
        return unique_sites, sorted_labels
    last_indices = np.empty_like(first_indices)
    last_indices[:-1] = first_indices[1:] - 1
    last_indices[-1] = len(sorted_sites) - 1
    final_labels = sorted_labels[last_indices]
    return unique_sites, final_labels

class ProteinGraphDataset(data.Dataset):
    """
    construct the dataset,radius = 15
    """
    def __init__(self, at_name, sr_name, name_seq, labels, Xs, seq_features, gly_sites, important_info, radius=5):
        super(ProteinGraphDataset, self).__init__()
        self.virus1_names = at_name
        self.virus2_names = sr_name
        # self.sequence1 = [name_seq[virus1] for virus1 in self.virus1_names]
        # self.sequence2 = [name_seq[virus2] for virus2 in self.virus2_names]
        self.labels = labels
        self.radius = radius
        self.Xs = Xs
        self.seq_features = seq_features
        self.important_sites, self.important_labels = important_info
        self.gly_sites = gly_sites
        
    def __len__(self): return len(self.virus1_names) # When the DataLoader is created: test_dataset.__len__() will be called
    
    def __getitem__(self, idx): return self._featurize_graph(idx) # When the DataLoader starts iterating, it calls the __getitem__(idx) method of the ProteinGraphDataset to get a sample. idx is the index of the sample in the current batch.
    
    def _featurize_graph(self, idx):
        virus1_name = self.virus1_names[idx]
        virus2_name = self.virus2_names[idx]

        with torch.no_grad():
            # get the atomic coordinates from ESMFold-predicted structures
            X1 = self.Xs[virus1_name]
            X2 = self.Xs[virus2_name]

            # get the sequence features
            seq1_feature = self.seq_features[virus1_name]
            seq2_feature = self.seq_features[virus2_name]

            # gly_sites
            gly_site_1 = self.gly_sites[virus1_name]
            gly_site_2 = self.gly_sites[virus2_name]
            important_sites_1, important_sites_labels_1 = merge_sites_labels(gly_site_1, self.important_sites, self.important_labels)
            important_sites_2, important_sites_labels_2 = merge_sites_labels(gly_site_2, self.important_sites, self.important_labels)
            
            # 确定一下序列中含gap的位置的index
            gap_indices1_selected = torch.nonzero(seq1_feature == letter_to_num['-'], as_tuple=True)
            gap_indices2_selected = torch.nonzero(seq2_feature == letter_to_num['-'], as_tuple=True)
            if len(gap_indices1_selected) == 0:
                gap_indices1_selected = torch.tensor([], dtype=torch.long)
                print(f'报错了, virus1_name:{virus1_name}\ngap_indices1_selected:{gap_indices1_selected}\nseq1_feature:{seq1_feature}\nletter_to_num{letter_to_num}')
            else:
                gap_indices1_selected = gap_indices1_selected[0]
            if len(gap_indices2_selected) == 0:
                gap_indices2_selected = torch.tensor([], dtype=torch.long)
                print(f'报错了, virus1_name:{virus2_name}\ngap_indices1_selected:{gap_indices2_selected}\nseq1_feature:{seq2_feature}\nletter_to_num{letter_to_num}')
            else:
                gap_indices2_selected = gap_indices2_selected[0]

            X_ca1 = X1[:, 1] # atom CA’s coordinates
            X_ca2 = X2[:, 1]

            # 按照阈值生成边
            edge_index1 = torch_geometric.nn.radius_graph(X_ca1, r=self.radius, loop=True, max_num_neighbors=1000) # Creates a graph structure based on radius neighborhoods, generates the edges (edge_index) of the graph, it checks the distance between each pair of points (nodes) and if the distance is less than the radius r, it creates an edge between them. loop: True means to add self-loop
            edge_index2 = torch_geometric.nn.radius_graph(X_ca2, r=self.radius, loop=True, max_num_neighbors=1000)

            # 生成mask，过滤gap索引的边
            mask1 = ~torch.isin(edge_index1[0], gap_indices1_selected) & ~torch.isin(edge_index1[1], gap_indices1_selected)
            mask2 = ~torch.isin(edge_index2[0], gap_indices2_selected) & ~torch.isin(edge_index2[1], gap_indices2_selected)
            edge_index1_masked = edge_index1[:, mask1]
            edge_index2_masked = edge_index2[:, mask2]

        # 只使用结构且全序列，把序列特征删掉了
        graph_data1 = torch_geometric.data.Data(name=virus1_name, seq=seq1_feature, X=X1, edge_index=edge_index1_masked, num_nodes=X1.shape[0], important_sites = important_sites_1, important_site_labels = important_sites_labels_1) # Construct a torch_geometric.data.Data object to store the graph structure and its associated features for direct use by the graph neural network. X: nodes's coordinates; seq: node num feature, mapping single atom to num; node_feat: nodes's extra feature
        graph_data2 = torch_geometric.data.Data(name=virus2_name, seq=seq2_feature, X=X2, edge_index=edge_index2_masked, num_nodes=X2.shape[0], important_sites = important_sites_2, important_site_labels = important_sites_labels_2)
        
        # Modified by zhouchunyan for model 6: 2025-03-07-18:49:30
        return graph_data1, graph_data2, torch.tensor(self.labels[idx], dtype=torch.float32)

def collate_fn(batch):
    graph_data1_list = [graph_data1 for graph_data1, _, _ in batch]
    graph_data2_list = [graph_data2 for _, graph_data2, _ in batch]
    labels = [label for _, _, label in batch]

    batch_graph_data1 = Batch.from_data_list(graph_data1_list)
    batch_graph_data2 = Batch.from_data_list(graph_data2_list)
    batch_labels = torch.stack(labels) 

    return batch_graph_data1, batch_graph_data2, batch_labels
