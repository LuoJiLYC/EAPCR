import json
import re
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
import numpy as np
from pathlib import Path
import os


def bin_features(input_file, n_bins=5, unique_threshold=3):

    dict_feature_dtype={}
    df_raw = pd.read_csv(input_file, header=0)

    df_bins = df_raw.copy(deep=True)
    
    # print(df_bins)
    # exit()
    
    # for col in df_bins.columns[:-1]:
    for col in df_bins.columns[1:]:
        col_data = df_bins[col]
        # col_dtype = feature_dtype[col]
        
        # print(col_data)
        # print(col_dtype)
        # exit()
        
        
        if is_string_dtype(col_data):
            dict_feature_dtype[col]='string'

        elif is_numeric_dtype(col_data) and col_data.nunique(dropna=True) > unique_threshold:
            # bins = pd.qcut(col_data, q=n_bins, duplicates="drop")
            # bins = pd.cut(col_data, bins=n_bins, duplicates="drop", include_lowest=True)
            bins = pd.cut(col_data, bins=n_bins, duplicates="drop")
            # bins = bins.cat.set_categories(cats)
            # print(bins)
            
            
            cats = bins.cat.categories
            # print(col, cats)
            # print(col, "requested n_bins=", n_bins, "actual bins=", len(cats))
            # print("cats:", list(map(str, cats)))
            # vc = bins.value_counts(dropna=False).sort_index()
            # print("bin counts:\n", vc)
            
            new_cats = list(cats)
            
            new_cats[0] = pd.Interval(left=-np.inf, right=cats[0].right, closed=cats[0].closed)
            new_cats[-1] = pd.Interval(left=cats[-1].left, right=np.inf, closed=cats[-1].closed)
            
            bins = bins.cat.rename_categories(new_cats)
            # print(bins)
            # exit()
            
            df_bins[col] = bins
            # print(df_bins[col])
            # exit()
            
            
            dict_feature_dtype[col]='numeric'
            
        else:
            dict_feature_dtype[col]='other'
            
        # exit()
    # print(df_bins)
    # exit()


    return df_raw, df_bins, dict_feature_dtype



def encode_to_id(df_binned, output_path, feature_dtype):


    mappings = {}
    offset = 0 

    df_encoded = df_binned.copy(deep=True)
    # feature_dtype = feature_dtype.copy(deep=True)

    # print(df_encoded)
    # exit()

    # for col in df_encoded.columns[:-1]:
    for col in df_encoded.columns[1:]:
        col_data = df_encoded[col]
        col_dtype = feature_dtype[col]

        mappings[col] = {'dtype': col_dtype}

        if col_dtype == "numeric" and hasattr(col_data, "cat"):
            cats = col_data.cat.categories  # 全量区间（包含空箱）
            codes = col_data.cat.codes.astype(np.int64)       # -1 表示 NaN/未分到箱
            # print(df_encoded[col].dtype)
            # print(cats)
            # print(codes)
            # exit()

            df_encoded[col] = (codes + offset).astype(np.int64)

            mappings[col].update({str(cat): int(offset + i) for i, cat in enumerate(cats)})
            offset += len(cats)
        else:
            local_codes, uniques = pd.factorize(col_data, sort=True)
            df_encoded[col] = (local_codes + offset).astype(int)

            mappings[col].update({str(val): int(offset + i) for i, val in enumerate(uniques)})
            offset += len(uniques)

    df_encoded.to_csv(output_path, index=False)
    print(f"Processing complete. Output ID file: {output_path}")

    mapping_json = str(Path(output_path).with_name("id_mapping.json"))
    with open(mapping_json, "w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=False, indent=2)
    print(f"Processing complete. Output mapping file: {mapping_json}")

    # print(mappings)
    # exit()
    return df_encoded, mappings



def summarize_after_id(df_raw, df_encoded, output_file):

    # df_raw = pd.read_csv(df_raw, header=0)
    rows = []

    for col in df_raw:
        col_orig = df_raw[col]
        col_id   = df_encoded[col]
        
        if is_string_dtype(col_orig):
            typ = "string"
            max_val = min_val = " - "
        elif is_numeric_dtype(col_orig):
            typ = "number"
            max_val = col_orig.max()
            min_val = col_orig.min()
        else:
            typ = str(col_orig.dtype)
            max_val = min_val = " - "

        rows.append({
            "feature": col,
            "type_orig": typ,
            "max": max_val,
            "min": min_val,
            "n_unique_orig": col_orig.nunique(dropna=True),
            "n_unique_id": col_id.nunique(dropna=True)
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_file, index=False)
    print(f"Processing complete. Output data summary file: {output_file}")



def apply_mappings_id_with_json(input_file, output_path, mapping_json, unique_threshold=3):

    df_raw = pd.read_csv(input_file, header=0)
    
    with open(mapping_json, "r", encoding="utf-8") as f:
        mappings = json.load(f)


    df_encoded = df_raw.copy(deep=True)
    for col in df_encoded.columns[:-1]:
        col_data = df_encoded[col]
        col_map = mappings[col] 

        if is_numeric_dtype(col_data) and col_data.nunique(dropna=True) > unique_threshold:
            intervals = list(col_map.keys())
            ids = np.array(list(col_map.values()))
            iv_index = _interval_strings_to_index(intervals, closed="right")
            col_pos = iv_index.get_indexer(col_data)
            col_mapped = np.where(col_pos>=0, ids[col_pos], -1)
            df_encoded[col] = col_mapped.astype(int)

        else:
            df_encoded[col] = col_data.map(lambda x: int(col_map.get(str(x), -1)))

    output_file = os.path.join(output_path, 'data_test_id.csv')
    df_encoded.to_csv(output_file, index=False)
    print(f"Processing complete. Output ID file: {output_file}")

    summary_file = os.path.join(output_path, 'data_test_summary.csv')
    summarize_after_id(df_raw, df_encoded, summary_file)



# def apply_mappings_id(input_file, output_path, mappings, unique_threshold=3):
def apply_mappings_id(input_file, output_path, mappings_file):

    df_raw = pd.read_csv(input_file, header=0)
    with open(mappings_file, "r", encoding="utf-8") as f:
        mappings = json.load(f)

    # print(df_raw)
    # print(mappings)
    # exit()

    df_encoded = df_raw.copy(deep=True)
    # for col in df_encoded.columns[:-1]:
    for col in df_encoded.columns[1:]:
        col_data = df_encoded[col]
        col_map = mappings[col] 

        # print(col_map)
        # print(col_map['dtype'])
        # exit()

        # if is_numeric_dtype(col_data) and col_data.nunique(dropna=True) > unique_threshold:
        if col_map['dtype'] == 'numeric':
            # print(col_map)
            # exit()
        
            intervals = list(col_map.keys())[1:]
            # print(intervals)
            # exit()
            
            ids = np.array(list(col_map.values())[1:])
            iv_index = _interval_strings_to_index(intervals, closed="right")
            col_pos = iv_index.get_indexer(col_data)
            col_mapped = np.where(col_pos>=0, ids[col_pos], -1)
            df_encoded[col] = col_mapped.astype(int)

        else:
        
            # df_encoded[col] = col_data.map(lambda x: int(col_map.get(str(x), -1)))
            encoded_values = []
            for x in col_data:
                keys_from_second  = list(col_map.keys())[1:]
                col_map_trimmed = {k: col_map[k] for k in keys_from_second}
                # print(col_map_trimmed)
                # exit()
                
                key = str(x)
                # print(key)
                # exit()
                # mapped = col_map_trimmed.get(key, -1)
                if key in col_map_trimmed:
                    mapped = col_map_trimmed[str(key)]
                else:
                    closest_str_key = min(col_map_trimmed.keys(), key=lambda k: abs(float(k) - float(key))) # 比较 |float(k) - key|
                    mapped = col_map_trimmed[closest_str_key]
                    
                # mapped = col_map.get(key, -1)
                encoded_values.append(int(mapped))

            df_encoded[col] = encoded_values


    output_file = os.path.join(output_path, 'data_test_id.csv')
    df_encoded.to_csv(output_file, index=False)
    print(f"Processing complete. Output ID file: {output_file}")

    summary_file = os.path.join(output_path, 'data_test_summary.csv')
    summarize_after_id(df_raw, df_encoded, summary_file)



def _interval_strings_to_index(interval_strs, closed="right"):
    """
    ['(-inf, 56.0]', '(56.0, 61.0]', ...]  →  IntervalIndex
    """
    pat = re.compile(r"[\[\(]\s*([-\w\.]+)\s*,\s*([-\w\.]+)\s*[\]\)]")

    tuples = []
    for s in interval_strs:
        m = pat.match(s)
        if m is None:
            # raise ValueError(f"非法区间格式: {s}")
            continue
        left_str, right_str = m.group(1), m.group(2)
        left  = -np.inf if left_str in ("-inf", "-Infinity") else float(left_str)
        right =  np.inf if right_str in ("inf",  "Infinity") else float(right_str)
        tuples.append((left, right))

    return pd.IntervalIndex.from_tuples(tuples, closed=closed)



def id_encoding_pipeline(input_path, output_path, n_bins=5, unique_threshold=3 ):

    os.makedirs(output_path, exist_ok=True)
    output_file_id = os.path.join(output_path, 'data_id.csv')
    output_file_summary = os.path.join(output_path, 'data_summary.csv')

    df_raw, df_binned, dict_feature_dtype = bin_features(input_path, n_bins, unique_threshold)
    # print(df_binned)
    # print(dict_feature_dtype)
    # exit()
    
    df_encoded, mappings = encode_to_id(df_binned, output_file_id, dict_feature_dtype)
    # print(df_encoded)
    # exit()
    
    
    summarize_after_id(df_raw, df_encoded, output_file_summary)

    # print(mappings)
    # exit()

    return mappings, dict_feature_dtype




