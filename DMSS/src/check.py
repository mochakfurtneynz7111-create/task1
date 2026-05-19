# deep_diagnosis.py
"""深度诊断：检查可能导致性能下降的其他原因"""

import os
import pickle
import pandas as pd
import numpy as np
import json
import glob

def check_data_consistency():
    """检查数据一致性"""
    
    print("="*70)
    print("数据一致性检查")
    print("="*70)
    
    issues = []
    
    # 1. 检查样本ID匹配
    print("\n[1] 检查样本ID匹配...")
    
    split_dir = 'splits/survival/TCGA_KIRC_overall_survival_k=0'
    train_csv = f'{split_dir}/train.csv'
    gene_csv = 'data_csvs/rna/hallmarks/KIRC/rna_clean.csv'
    
    if os.path.exists(train_csv) and os.path.exists(gene_csv):
        df_split = pd.read_csv(train_csv)
        df_gene = pd.read_csv(gene_csv, index_col=0)
        
        split_ids = set(df_split['case_id'].values)
        gene_ids = set(df_gene.index.values)
        
        overlap = split_ids & gene_ids
        missing_in_gene = split_ids - gene_ids
        
        print(f"  Split样本数: {len(split_ids)}")
        print(f"  Gene样本数: {len(gene_ids)}")
        print(f"  重叠样本数: {len(overlap)}")
        print(f"  匹配率: {len(overlap)/len(split_ids)*100:.1f}%")
        
        if len(missing_in_gene) > 0:
            print(f"  ⚠ {len(missing_in_gene)} 个样本在基因数据中缺失")
            issues.append(f"基因数据缺失 {len(missing_in_gene)} 个样本")
            print(f"    示例: {list(missing_in_gene)[:3]}")
    
    # 2. 检查基因数据质量
    print("\n[2] 检查基因数据质量...")
    
    if os.path.exists(gene_csv):
        df_gene = pd.read_csv(gene_csv, index_col=0)
        
        # 检查NaN
        nan_count = df_gene.isna().sum().sum()
        if nan_count > 0:
            print(f"  ⚠ 包含 {nan_count} 个NaN值")
            issues.append(f"基因数据包含 {nan_count} 个NaN")
        else:
            print(f"  ✓ 无NaN值")
        
        # 检查数值范围
        print(f"  值范围: [{df_gene.min().min():.3f}, {df_gene.max().max():.3f}]")
        print(f"  均值: {df_gene.mean().mean():.3f}")
        print(f"  标准差: {df_gene.std().mean():.3f}")
        
        # 检查是否已归一化
        sample_means = df_gene.mean(axis=1)
        sample_stds = df_gene.std(axis=1)
        
        if abs(sample_means.mean()) < 0.1 and abs(sample_stds.mean() - 1.0) < 0.1:
            print(f"  ✓ 数据已标准化 (Z-score)")
        else:
            print(f"  ⚠ 数据可能未标准化")
            print(f"    样本均值的均值: {sample_means.mean():.3f} (应接近0)")
            print(f"    样本标准差的均值: {sample_stds.mean():.3f} (应接近1)")
            issues.append("基因数据可能未正确标准化")
    
    # 3. 检查通路定义
    print("\n[3] 检查通路定义...")
    
    sig_path = 'data_csvs/rna/metadata/hallmarks_signatures.csv'
    if os.path.exists(sig_path):
        df_sig = pd.read_csv(sig_path)
        print(f"  通路数量: {len(df_sig)}")
        
        # 检查基因覆盖率
        if os.path.exists(gene_csv):
            available_genes = set(df_gene.columns)
            
            total_pathway_genes = 0
            matched_genes = 0
            
            for idx, row in df_sig.iterrows():
                # 假设genes列是逗号分隔的
                if 'genes' in row:
                    genes = str(row['genes']).split(',')
                    genes = [g.strip() for g in genes]
                    total_pathway_genes += len(genes)
                    matched_genes += len(set(genes) & available_genes)
            
            if total_pathway_genes > 0:
                coverage = matched_genes / total_pathway_genes * 100
                print(f"  基因覆盖率: {coverage:.1f}% ({matched_genes}/{total_pathway_genes})")
                
                if coverage < 80:
                    issues.append(f"通路基因覆盖率低: {coverage:.1f}%")
    
    # 4. 检查训练配置
    print("\n[4] 检查训练配置...")
    
    # 查找最近的训练结果
    result_pattern = 'results/KIRC_survival*/k=0/*/config.json'
    config_files = glob.glob(result_pattern)
    
    if config_files:
        latest_config = sorted(config_files)[-1]
        print(f"  最新配置: {latest_config}")
        
        with open(latest_config, 'r') as f:
            config = json.load(f)
        
        # 检查关键参数
        critical_params = {
            'model_histo_type': 'PANTHER',
            'model_mm_type': 'coattn',
            'loss_fn': 'cox',
            'n_proto': 16,
            'em_iter': 1,
            'tau': 1.0,
            'ot_eps': 1.0,
            'load_proto': True,
        }
        
        print(f"\n  关键参数检查:")
        for param, expected in critical_params.items():
            actual = config.get(param, 'NOT_FOUND')
            match = '✓' if actual == expected else '✗'
            print(f"    {match} {param}: {actual} (期望: {expected})")
            
            if actual != expected:
                issues.append(f"参数不匹配: {param}={actual}, 期望{expected}")
        
        # 检查基因模态是否启用
        omics_modality = config.get('omics_modality', 'NOT_FOUND')
        if omics_modality == 'NOT_FOUND' or omics_modality is None:
            print(f"  ✗ 基因模态未启用!")
            issues.append("基因模态未启用")
        else:
            print(f"  ✓ 基因模态: {omics_modality}")
    else:
        print(f"  未找到训练结果")
    
    # 总结
    print("\n" + "="*70)
    if not issues:
        print("✅ 所有检查通过!")
    else:
        print(f"❌ 发现 {len(issues)} 个问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    
    return issues


def check_model_outputs():
    """检查模型输出和性能"""
    
    print("\n" + "="*70)
    print("模型输出检查")
    print("="*70)
    
    # 查找结果文件
    result_pattern = 'results/KIRC_survival*/k=*/*/summary.csv.json'
    result_files = glob.glob(result_pattern)
    
    if not result_files:
        print("未找到训练结果")
        return
    
    print(f"\n找到 {len(result_files)} 个结果文件\n")
    
    # 收集C-Index
    all_cindices = []
    
    for result_file in sorted(result_files):
        try:
            with open(result_file, 'r') as f:
                results = json.load(f)
            
            fold = result_file.split('k=')[1].split('/')[0]
            
            cindex_val = results.get('cindex_val', [None])[0]
            cindex_test = results.get('cindex_test', [None])[0]
            
            print(f"Fold {fold}:")
            print(f"  验证集 C-Index: {cindex_val:.4f if cindex_val else 'N/A'}")
            print(f"  测试集 C-Index: {cindex_test:.4f if cindex_test else 'N/A'}")
            
            if cindex_test:
                all_cindices.append(cindex_test)
        
        except Exception as e:
            print(f"读取 {result_file} 失败: {e}")
    
    # 统计
    if all_cindices:
        print(f"\n总体统计:")
        print(f"  平均 C-Index: {np.mean(all_cindices):.4f}")
        print(f"  标准差: {np.std(all_cindices):.4f}")
        print(f"  范围: [{np.min(all_cindices):.4f}, {np.max(all_cindices):.4f}]")
        
        target_cindex = 0.774
        print(f"\n与论文对比:")
        print(f"  论文报告 (KIRC): {target_cindex}")
        print(f"  当前结果: {np.mean(all_cindices):.4f}")
        print(f"  差距: {(np.mean(all_cindices) - target_cindex):.4f}")
        
        if np.mean(all_cindices) < target_cindex - 0.05:
            print(f"  ⚠ 性能明显低于论文")
        elif np.mean(all_cindices) < target_cindex:
            print(f"  ⚠ 性能略低于论文")
        else:
            print(f"  ✓ 性能达到或超过论文")


def suggest_fixes():
    """根据诊断结果给出建议"""
    
    print("\n" + "="*70)
    print("可能的问题和解决方案")
    print("="*70)
    
    suggestions = """
    基于常见的性能问题，按优先级排序:

    【高优先级】
    1. 基因数据未加载
       检查: config.json 中 omics_modality 是否为 None
       解决: 确保运行命令中包含 --omics_modality hallmarks

    2. 多模态融合未启用  
       检查: config.json 中 model_mm_type
       解决: 确保 --model_mm_type coattn

    3. 样本ID不匹配
       检查: 基因数据和split文件的case_id是否一致
       解决: 统一样本ID格式 (TCGA-XX-XXXX)

    【中优先级】
    4. 学习率设置
       检查: config.json 中 lr 和 lr_scheduler
       推荐: lr=0.0001, lr_scheduler=cosine

    5. 训练轮数不足
       检查: max_epochs 是否 >= 100
       推荐: max_epochs=200

    6. 早停过早
       检查: early_stopping 的 patience
       推荐: patience >= 20

    【低优先级】  
    7. 批次大小
       推荐: batch_size=64

    8. 原型数量
       确认: n_proto=16

    9. 随机种子
       确认: seed=1
    """
    
    print(suggestions)


if __name__ == '__main__':
    # 运行所有检查
    issues = check_data_consistency()
    check_model_outputs()
    suggest_fixes()
    
    print("\n" + "="*70)
    print("诊断完成!")
    print("="*70)