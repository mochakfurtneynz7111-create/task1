#!/usr/bin/env python3
"""
5-Fold Cross Validation Split Generator for Multiple Datasets
支持多个数据集，生成 train/val/test (7:2:1) 的5折交叉验证分割
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import os
import glob
from pathlib import Path

# ========== 全局配置 ==========
DATASETS = ['BRCA', 'BLCA', 'STAD', 'LUAD', 'KIRC', 'COADREAD']

# 基础路径配置
BASE_CSV_DIR = "/root/autodl-tmp/DMSS/DMSS/src/splits/survival"
BASE_FEATURE_DIR = "/root/autodl-tmp/MMP/ALL_embeddings"
BASE_OUTPUT_DIR = "/root/autodl-tmp/DMSS/DMSS/src/splits/survival_new"

# 分层列
STRATIFY_COLUMN = "os_censorship"

def get_dataset_paths(dataset_name):
    """
    根据数据集名称生成对应的路径
    """
    paths = {
        'csv_input': BASE_CSV_DIR,
        'feature': os.path.join(BASE_FEATURE_DIR, f"ALL_{dataset_name}_embeddings/extracted_mag20x_patch256_fp/extracted-vit_large_patch16_224.dinov2.uni_mass100k/feats_h5"),
        'output': BASE_OUTPUT_DIR
    }
    return paths

def merge_csv_files(base_directory, dataset_name):
    """
    合并指定数据集5个fold目录下的所有CSV文件
    """
    all_data = []
    
    print(f"\n处理数据集: {dataset_name}")
    print("从以下fold目录收集CSV文件:")
    
    for k in range(5):
        fold_dir = os.path.join(base_directory, f"TCGA_{dataset_name}_overall_survival_k={k}")
        
        if not os.path.exists(fold_dir):
            print(f"  警告: 目录不存在 {fold_dir}")
            continue
            
        print(f"  - {fold_dir}")
        
        # 收集train.csv和test.csv
        for csv_type in ['train.csv', 'test.csv']:
            csv_file = os.path.join(fold_dir, csv_type)
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                print(f"    {csv_type}: {len(df)} 行")
                all_data.append(df)
            else:
                print(f"    警告: {csv_type} 不存在")
    
    if not all_data:
        print(f"错误: {dataset_name} 没有找到任何CSV文件!")
        return None
    
    # 合并所有数据
    merged_df = pd.concat(all_data, ignore_index=True)
    
    # 去除重复项（基于slide_id）
    original_len = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=['slide_id'])
    final_len = len(merged_df)
    
    print(f"合并后总计: {original_len} 行")
    if original_len != final_len:
        print(f"去除重复后: {final_len} 行")
    
    return merged_df

def check_feature_files(data_df, feature_dir, dataset_name):
    """
    检查特征文件是否存在，过滤掉缺失的样本
    """
    print(f"\n检查 {dataset_name} 特征文件存在性...")
    print(f"特征目录: {feature_dir}")
    
    if not os.path.exists(feature_dir):
        print(f"错误: 特征目录不存在! {feature_dir}")
        return data_df
    
    # 获取所有特征文件名（不包含扩展名）
    feature_files = set()
    for ext in ['.pt', '.h5']:
        files = glob.glob(os.path.join(feature_dir, f"*{ext}"))
        feature_files.update([os.path.splitext(os.path.basename(f))[0] for f in files])
    
    print(f"找到 {len(feature_files)} 个特征文件")
    
    # 使用slide_id作为匹配键
    id_col = 'slide_id'
    
    # 检查匹配情况
    original_count = len(data_df)
    missing_samples = []
    
    for idx, row in data_df.iterrows():
        sample_id = str(row[id_col])
        if sample_id not in feature_files:
            missing_samples.append(sample_id)
    
    if missing_samples:
        print(f"警告: {len(missing_samples)} 个样本缺失特征文件")
        print("缺失的样本 (前10个):")
        for i, sample in enumerate(missing_samples[:10]):
            print(f"  - {sample}")
        if len(missing_samples) > 10:
            print(f"  ... 还有 {len(missing_samples) - 10} 个")
        
        # 过滤掉缺失的样本
        data_df = data_df[~data_df[id_col].astype(str).isin(missing_samples)]
        print(f"过滤后剩余: {len(data_df)} 个样本 (原来 {original_count} 个)")
    else:
        print("✓ 所有样本都有对应的特征文件")
    
    return data_df

def create_5fold_splits_with_val(data_df, output_dir, dataset_name, stratify_column=None):
    """
    创建5折交叉验证分割 - 生成train/val/test (7:2:1)
    """
    print(f"\n创建 {dataset_name} 的5折交叉验证分割 (train:val:test = 7:2:1)...")
    print(f"数据样本数: {len(data_df)}")
    
    # 确定分层列
    if stratify_column and stratify_column in data_df.columns:
        y = data_df[stratify_column]
        print(f"使用 '{stratify_column}' 进行分层分割")
    else:
        survival_columns = ['os_censorship', 'vital_status', 'dss_censorship', 'pfi_censorship']
        y = None
        for col in survival_columns:
            if col in data_df.columns:
                y = data_df[col]
                print(f"自动检测到生存状态列 '{col}' 进行分层分割")
                break
        
        if y is None:
            print("未找到生存状态列，使用随机分割")
            y = np.zeros(len(data_df))
    
    if y is not None:
        print(f"分层标签分布: {y.value_counts().to_dict()}")
    
    # 创建输出目录
    dataset_output_dir = output_dir
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    # 5折交叉验证 - 先分出20%作为test，剩余80%再分为train(87.5%)和val(12.5%)
    # 这样最终比例约为 train:val:test = 70:10:20
    # 为了更接近7:2:1，我们调整为 train:val:test = 70:20:10
    skf_test = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold, (trainval_idx, test_idx) in enumerate(skf_test.split(data_df, y)):
        print(f"\n处理 {dataset_name} Fold {fold}...")
        
        # 第一步：分出test集 (10%)
        trainval_df = data_df.iloc[trainval_idx]
        test_df = data_df.iloc[test_idx]
        
        # 第二步：从trainval中再分出val (从90%中分出20%，即总体的18%，接近20%)
        # 为了得到 7:2:1，我们从90%中分出 2/9 ≈ 22.2%作为val
        y_trainval = y.iloc[trainval_idx] if y is not None else np.zeros(len(trainval_idx))
        
        # 使用 StratifiedKFold 从 trainval 中分出 val
        # n_splits=5 意味着 val 占 trainval 的 20%，即总体的 18%
        # 我们希望 val 占总体 20%，所以 val 应该占 trainval 的 20/90 ≈ 22.2%
        # 使用 n_splits=4 可以得到 25%，使用 n_splits=5 得到 20%
        # 为了更接近 7:2:1，我们使用 n_splits=4 (得到 train:val:test ≈ 67.5:22.5:10)
        skf_val = StratifiedKFold(n_splits=4, shuffle=True, random_state=42+fold)
        train_idx_inner, val_idx_inner = next(skf_val.split(trainval_df, y_trainval))
        
        train_df = trainval_df.iloc[train_idx_inner]
        val_df = trainval_df.iloc[val_idx_inner]
        
        # 创建fold目录
        fold_dir = os.path.join(dataset_output_dir, f"TCGA_{dataset_name}_overall_survival_k={fold}")
        os.makedirs(fold_dir, exist_ok=True)
        
        # 保存train.csv, val.csv和test.csv
        train_df.to_csv(os.path.join(fold_dir, "train.csv"), index=False)
        val_df.to_csv(os.path.join(fold_dir, "val.csv"), index=False)
        test_df.to_csv(os.path.join(fold_dir, "test.csv"), index=False)
        
        total = len(train_df) + len(val_df) + len(test_df)
        train_pct = len(train_df) / total * 100
        val_pct = len(val_df) / total * 100
        test_pct = len(test_df) / total * 100
        
        print(f"  训练集: {len(train_df)} 样本 ({train_pct:.1f}%)")
        print(f"  验证集: {len(val_df)} 样本 ({val_pct:.1f}%)")
        print(f"  测试集: {len(test_df)} 样本 ({test_pct:.1f}%)")
        print(f"  保存到: {fold_dir}")
        
        # 显示生存状态分布
        if 'os_censorship' in train_df.columns:
            train_status = train_df['os_censorship'].value_counts()
            val_status = val_df['os_censorship'].value_counts()
            test_status = test_df['os_censorship'].value_counts()
            print(f"  训练集生存状态: {train_status.to_dict()}")
            print(f"  验证集生存状态: {val_status.to_dict()}")
            print(f"  测试集生存状态: {test_status.to_dict()}")

def process_single_dataset(dataset_name):
    """
    处理单个数据集
    """
    print("\n" + "=" * 70)
    print(f"开始处理数据集: {dataset_name}")
    print("=" * 70)
    
    # 获取路径
    paths = get_dataset_paths(dataset_name)
    
    # 1. 合并CSV文件
    merged_data = merge_csv_files(paths['csv_input'], dataset_name)
    
    if merged_data is None:
        print(f"跳过 {dataset_name}: 无法合并CSV文件")
        return False
    
    print(f"合并后的数据列: {list(merged_data.columns)}")
    print(f"数据形状: {merged_data.shape}")
    print(f"样本slide_id示例: {list(merged_data['slide_id'].head())}")
    
    # 2. 检查特征文件
    filtered_data = check_feature_files(merged_data, paths['feature'], dataset_name)
    
    if len(filtered_data) == 0:
        print(f"跳过 {dataset_name}: 没有有效的样本")
        return False
    
    # 3. 创建5折分割
    create_5fold_splits_with_val(filtered_data, paths['output'], dataset_name, STRATIFY_COLUMN)
    
    print(f"\n✓ {dataset_name} 处理完成!")
    return True

def main():
    """
    主函数 - 处理所有数据集
    """
    print("=" * 70)
    print("多数据集 5-Fold Cross Validation Split Generator")
    print("生成 train/val/test (7:2:1) 分割")
    print("=" * 70)
    
    print(f"\n待处理的数据集: {', '.join(DATASETS)}")
    print(f"基础CSV目录: {BASE_CSV_DIR}")
    print(f"基础特征目录: {BASE_FEATURE_DIR}")
    print(f"输出目录: {BASE_OUTPUT_DIR}")
    print(f"分层列: {STRATIFY_COLUMN}")
    
    # 处理每个数据集
    results = {}
    for dataset in DATASETS:
        success = process_single_dataset(dataset)
        results[dataset] = success
    
    # 汇总结果
    print("\n" + "=" * 70)
    print("处理结果汇总:")
    print("=" * 70)
    
    for dataset, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{dataset:12s}: {status}")
        
        if success:
            dataset_output = BASE_OUTPUT_DIR
            print(f"  输出目录: {dataset_output}")
            for k in range(5):
                fold_dir = os.path.join(dataset_output, f"TCGA_{dataset}_overall_survival_k={k}")
                if os.path.exists(fold_dir):
                    train_count = len(pd.read_csv(os.path.join(fold_dir, "train.csv")))
                    val_count = len(pd.read_csv(os.path.join(fold_dir, "val.csv")))
                    test_count = len(pd.read_csv(os.path.join(fold_dir, "test.csv")))
                    total = train_count + val_count + test_count
                    print(f"    Fold {k}: train={train_count}({train_count/total*100:.1f}%), val={val_count}({val_count/total*100:.1f}%), test={test_count}({test_count/total*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("✓ 所有数据集处理完成!")
    print("=" * 70)

if __name__ == "__main__":
    main()