#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速预处理TCGA Omics数据
直接运行此脚本即可
"""

import pandas as pd
import sys

# ==================== 配置区域 ====================
# 请修改以下路径为你的实际文件路径

INPUT_RNA_FILE = 'old_rna_clean.csv'  # 你的原始RNA数据文件
OUTPUT_RNA_FILE = 'rna_clean.csv'  # 输出的处理后文件

SAMPLE_COLUMN_NAME = 'sample'  # 你的RNA数据中样本ID的列名
KEEP_BARCODE_PARTS = 3  # TCGA-A1-A0SB 是3部分，TCGA-A1 是2部分

# 可选：提供这些文件可以进行验证
HISTO_FILE = None  # 'your_histo_split.csv'  # 病理数据文件（可选）
SIGNATURE_FILE = None  # './data_csvs/rna/metadata/hallmarks_signatures.csv'  # signatures文件（可选）

# ==================================================


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("TCGA Omics 数据快速预处理")
    print("=" * 60 + "\n")
    
    # 1. 读取数据
    print("步骤1: 读取数据...")
    try:
        df = pd.read_csv(INPUT_RNA_FILE)
        print(f"✓ 成功读取: {df.shape[0]} 行 × {df.shape[1]} 列")
        
        # 删除 Unnamed: 0 等无用列
        unnamed_cols = [col for col in df.columns if col.startswith('Unnamed:')]
        if unnamed_cols:
            print(f"⚠️  发现无用列: {unnamed_cols}")
            df = df.drop(columns=unnamed_cols)
            print(f"✓ 已删除无用列，当前: {df.shape[0]} 行 × {df.shape[1]} 列")
            
    except FileNotFoundError:
        print(f"❌ 错误: 找不到文件 '{INPUT_RNA_FILE}'")
        print("请修改脚本开头的 INPUT_RNA_FILE 路径")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        sys.exit(1)
    
    # 2. 重命名列
    print(f"\n步骤2: 重命名样本ID列...")
    if SAMPLE_COLUMN_NAME in df.columns:
        df = df.rename(columns={SAMPLE_COLUMN_NAME: 'case_id'})
        print(f"✓ '{SAMPLE_COLUMN_NAME}' -> 'case_id'")
    elif 'case_id' in df.columns:
        print(f"✓ 已有 'case_id' 列")
    else:
        print(f"❌ 错误: 找不到列 '{SAMPLE_COLUMN_NAME}'")
        print(f"可用列: {df.columns.tolist()[:10]}")
        sys.exit(1)
    
    print(f"原始样本ID示例: {df['case_id'].iloc[0]}")
    
    # 3. 截取TCGA barcode
    print(f"\n步骤3: 截取TCGA barcode (保留前{KEEP_BARCODE_PARTS}部分)...")
    
    def truncate_barcode(barcode):
        if pd.isna(barcode):
            return barcode
        parts = str(barcode).split('-')
        if len(parts) >= KEEP_BARCODE_PARTS:
            return '-'.join(parts[:KEEP_BARCODE_PARTS])
        return str(barcode)
    
    original_example = df['case_id'].iloc[0]
    df['case_id'] = df['case_id'].apply(truncate_barcode)
    new_example = df['case_id'].iloc[0]
    
    print(f"✓ 转换示例: {original_example} -> {new_example}")
    
    # 4. 处理重复
    print(f"\n步骤4: 处理重复样本...")
    before_dedup = len(df)
    df = df[~df['case_id'].duplicated(keep='first')]
    after_dedup = len(df)
    
    if before_dedup > after_dedup:
        print(f"⚠️  删除了 {before_dedup - after_dedup} 个重复样本")
    print(f"✓ 当前样本数: {after_dedup}")
    
    # 5. 清理缺失值
    print(f"\n步骤5: 清理数据...")
    df = df[~df['case_id'].isna()]
    df['case_id'] = df['case_id'].astype(str)
    
    gene_cols = [col for col in df.columns if col != 'case_id']
    df[gene_cols] = df[gene_cols].fillna(0)
    
    print(f"✓ 最终样本数: {len(df)}")
    print(f"✓ 基因数量: {len(gene_cols)}")
    
    # 6. 调整列顺序
    df = df[['case_id'] + gene_cols]
    
    # 7. 验证（如果提供了验证文件）
    if HISTO_FILE:
        print(f"\n步骤6: 与病理数据匹配验证...")
        try:
            df_histo = pd.read_csv(HISTO_FILE)
            if 'case_id' in df_histo.columns:
                common = set(df['case_id']) & set(df_histo['case_id'].astype(str))
                print(f"✓ 共同样本: {len(common)} / {len(df)}")
        except Exception as e:
            print(f"⚠️  无法验证: {e}")
    
    if SIGNATURE_FILE:
        print(f"\n步骤7: 与Signatures匹配验证...")
        try:
            df_sig = pd.read_csv(SIGNATURE_FILE)
            sig_genes = set()
            for col in df_sig.columns:
                sig_genes.update(df_sig[col].dropna().unique())
            matched = set(gene_cols) & sig_genes
            print(f"✓ 匹配基因: {len(matched)} / {len(sig_genes)} ({len(matched)/len(sig_genes)*100:.1f}%)")
        except Exception as e:
            print(f"⚠️  无法验证: {e}")
    
    # 8. 保存
    print(f"\n步骤8: 保存处理后的文件...")
    try:
        df.to_csv(OUTPUT_RNA_FILE, index=False)
        print(f"✓ 文件已保存: {OUTPUT_RNA_FILE}")
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        sys.exit(1)
    
    # 9. 显示摘要
    print("\n" + "=" * 60)
    print("✓ 处理完成!")
    print("=" * 60)
    print(f"输入文件: {INPUT_RNA_FILE}")
    print(f"输出文件: {OUTPUT_RNA_FILE}")
    print(f"样本数量: {len(df)}")
    print(f"基因数量: {len(gene_cols)}")
    print(f"\n样本ID示例:")
    for i, cid in enumerate(df['case_id'].head(5)):
        print(f"  {i+1}. {cid}")
    print("\n数据预览:")
    print(df.head())
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()