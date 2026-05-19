#!/usr/bin/env python3
"""
5-Fold Cross Validation Split Generator for DMSS
将多个CSV文件合并后重新生成5折交叉验证数据分割
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import os
import glob
from pathlib import Path

def merge_csv_files(base_directory):
    """
    合并5个fold目录下的所有CSV文件
    """
    all_data = []
    
    print("从以下fold目录收集CSV文件:")
    for k in range(5):
        fold_dir = os.path.join(base_directory, f"TCGA_COADREAD_overall_survival_k={k}")
        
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
        print("错误: 没有找到任何CSV文件!")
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

def check_feature_files(data_df, feature_dir):
    """
    检查特征文件是否存在，过滤掉缺失的样本
    """
    print(f"\n检查特征文件存在性...")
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
    print(f"使用 '{id_col}' 作为样本ID列")
    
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

def create_5fold_splits(data_df, output_dir, stratify_column=None):
    """
    创建5折交叉验证分割 - 只生成train.csv和test.csv（与原始结构一致）
    """
    print(f"\n创建5折交叉验证分割...")
    print(f"数据样本数: {len(data_df)}")
    
    # 确定分层列 - 使用生存状态进行分层
    if stratify_column and stratify_column in data_df.columns:
        y = data_df[stratify_column]
        print(f"使用 '{stratify_column}' 进行分层分割")
    else:
        # 寻找生存相关的列进行分层
        survival_columns = ['os_censorship', 'vital_status', 'dss_censorship', 'pfi_censorship']
        y = None
        for col in survival_columns:
            if col in data_df.columns:
                y = data_df[col]
                print(f"自动检测到生存状态列 '{col}' 进行分层分割")
                break
        
        if y is None:
            print("未找到生存状态列，使用随机分割")
            y = np.zeros(len(data_df))  # 虚拟标签用于随机分割
    
    if y is not None:
        print(f"分层标签分布: {y.value_counts().to_dict()}")
    
    # 先备份原有的fold目录
    backup_dir = output_dir + "_backup_" + str(int(pd.Timestamp.now().timestamp()))
    if os.path.exists(output_dir):
        print(f"备份原有数据到: {backup_dir}")
        os.rename(output_dir, backup_dir)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 5折交叉验证 - 每fold的test比例约为20%
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(data_df, y)):
        print(f"\n处理 Fold {fold}...")
        
        # 直接分割为训练集和测试集
        train_df = data_df.iloc[train_idx]
        test_df = data_df.iloc[test_idx]
        
        # 创建fold目录
        fold_dir = os.path.join(output_dir, f"TCGA_COADREAD_overall_survival_k={fold}")
        os.makedirs(fold_dir, exist_ok=True)
        
        # 只保存train.csv和test.csv（与原始结构一致）
        train_df.to_csv(os.path.join(fold_dir, "train.csv"), index=False)
        test_df.to_csv(os.path.join(fold_dir, "test.csv"), index=False)
        
        print(f"  训练集: {len(train_df)} 样本")
        print(f"  测试集: {len(test_df)} 样本")
        print(f"  保存到: {fold_dir}")
        
        # 显示生存状态分布（如果有的话）
        if 'os_censorship' in train_df.columns:
            train_status = train_df['os_censorship'].value_counts()
            test_status = test_df['os_censorship'].value_counts()
            print(f"  训练集生存状态: {train_status.to_dict()}")
            print(f"  测试集生存状态: {test_status.to_dict()}")
def main():
    """
    主函数 - 修改这里的路径配置
    """
    # ========== 配置区域 - 请根据你的实际情况修改 ==========
    
    # 1. 原始fold目录的父目录
    csv_input_dir = "/root/autodl-tmp/DMSS/DMSS/src/splits/survival"
    
    # 2. 特征文件目录（h5格式）
    feature_dir = "/root/autodl-tmp/MMP/ALL_embeddings/ALL_COADREAD_embeddings/extracted_mag20x_patch256_fp/extracted-vit_large_patch16_224.dinov2.uni_mass100k/feats_h5"
    
    # 3. 输出目录（重新生成的目录）
    output_dir = "/root/autodl-tmp/DMSS/DMSS/src/splits/survival_new"
    
    # 4. 分层分割的列名（用于生存分析，推荐使用os_censorship）
    stratify_column = "os_censorship"  # 生存状态用于分层
    
    # ========== 执行流程 ==========
    
    print("=" * 60)
    print("5-Fold Cross Validation Split Generator for DMSS")
    print("基于现有的5个fold目录重新生成分割")
    print("=" * 60)
    
    # 1. 合并现有fold中的CSV文件
    print("\n1. 从现有fold目录合并CSV文件...")
    merged_data = merge_csv_files(csv_input_dir)
    
    if merged_data is None:
        print("错误: 无法合并CSV文件!")
        return
    
    print(f"合并后的数据列: {list(merged_data.columns)}")
    print(f"数据形状: {merged_data.shape}")
    
    # 显示几个样本的slide_id
    print(f"样本slide_id示例: {list(merged_data['slide_id'].head())}")
    
    # 2. 检查特征文件存在性
    print("\n2. 检查特征文件...")
    filtered_data = check_feature_files(merged_data, feature_dir)
    
    if len(filtered_data) == 0:
        print("错误: 没有有效的样本!")
        return
    
    # 3. 创建5折分割
    print("\n3. 创建5折交叉验证分割...")
    create_5fold_splits(filtered_data, output_dir, stratify_column)
    
    print("\n" + "=" * 60)
    print("✓ 5折交叉验证分割创建完成!")
    print(f"输出目录: {output_dir}")
    print("生成的目录（只包含train.csv和test.csv）:")
    for k in range(5):
        fold_dir = os.path.join(output_dir, f"TCGA_COADREAD_overall_survival_k={k}")
        if os.path.exists(fold_dir):
            print(f"  - {fold_dir}")
            train_count = len(pd.read_csv(os.path.join(fold_dir, "train.csv")))
            test_count = len(pd.read_csv(os.path.join(fold_dir, "test.csv")))
            print(f"    train: {train_count}, test: {test_count}")
    
    print("\n使用建议:")
    print("1. 检查新生成的分割是否满意")
    print("2. 如果满意，可以替换原来的目录:")
    print(f"   mv {csv_input_dir} {csv_input_dir}_old")
    print(f"   mv {output_dir} {csv_input_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()