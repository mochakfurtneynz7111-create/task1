# 创建脚本 analyze_graph_quality.py
import numpy as np
from utils.file_utils import load_pkl

leiden_path = "/root/autodl-tmp/DMSS/DMSS/src/splits/survival_UNI/TCGA_COADREAD_overall_survival_k=0/prototypes/prototypes_c11_extracted-vit_large_patch16_224.dinov2.uni_mass100k_leiden_res0.1_num_1.0e+05.pkl"
proto_dict = load_pkl(leiden_path)

feature_adj = proto_dict['feature_adjacency']
n_proto = proto_dict['n_proto']

# 计算图统计量
sparsity = feature_adj.sum() / (n_proto ** 2)
avg_degree = feature_adj.sum(axis=1).mean()
max_degree = feature_adj.sum(axis=1).max()
min_degree = feature_adj.sum(axis=1).min()

print(f"Graph Quality Analysis")
print(f"="*60)
print(f"Number of prototypes: {n_proto}")
print(f"Sparsity: {sparsity:.3f}")
print(f"Avg degree: {avg_degree:.1f}")
print(f"Max degree: {max_degree}")
print(f"Min degree: {min_degree}")
print(f"="*60)

# 警告
if sparsity > 0.6:
    print("⚠️ Graph is too dense - may need to reduce k")
elif sparsity < 0.05:
    print("⚠️ Graph is too sparse - may need to increase k")
else:
    print("✓ Graph sparsity looks good")

if min_degree == 0:
    print("⚠️ Some prototypes are isolated!")