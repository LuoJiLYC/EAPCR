"""
将 Erhai_1230.csv 转换为 GDN 所需格式
运行位置：GDN 仓库根目录
用法：python prepare_erhai.py

输出：
  data/erhai/list.txt
  data/erhai/train.csv   
  data/erhai/test.csv    
"""

import pandas as pd
import os


csv_path    = '../../data/Erhai_1230.csv'
output_dir  = 'data/erhai'
os.makedirs(output_dir, exist_ok=True)



df = pd.read_csv(csv_path)

label_col    = df.columns[0] 
feature_cols = df.columns[1:].tolist() 

print(f"总样本数   : {len(df)}")
print(f"特征列数   : {len(feature_cols)}")
print(f"正常样本(0): {(df[label_col] == 0).sum()}")
print(f"异常样本(1): {(df[label_col] == 1).sum()}")




with open(os.path.join(output_dir, 'list.txt'), 'w', encoding='utf-8') as f:
    for col in feature_cols:
        f.write(col + '\n')




train_out.insert(0, 'index', range(len(train_out)))
train_out.to_csv(os.path.join(output_dir, 'train.csv'), index=False)




test_out = df[feature_cols].copy()
test_out.insert(0, 'index', range(len(test_out)))
test_out['attack'] = df[label_col].values
test_out.to_csv(os.path.join(output_dir, 'test.csv'), index=False)




print(f"\n✅ 文件已生成：")
print(f"  {output_dir}/list.txt  ({len(feature_cols)} 个特征)")
print(f"  {output_dir}/train.csv ({len(train_out)} 行)")
print(f"  {output_dir}/test.csv  ({len(test_out)} 行，含 attack 列)")
print(f"\ntrain.csv 前3行：")
print(pd.read_csv(os.path.join(output_dir, 'train.csv')).head(3).to_string())
print(f"\ntest.csv 前3行（后3列）：")
test_preview = pd.read_csv(os.path.join(output_dir, 'test.csv'))
print(test_preview[['index'] + feature_cols[-2:] + ['attack']].head(3).to_string())
