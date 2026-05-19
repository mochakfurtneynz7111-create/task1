import sys
sys.path.append('src')

from wsi_datasets import WSIProtoDataset
import pandas as pd

# 创建一个简单的测试DataFrame
df = pd.DataFrame({
    'slide_id': ['TCGA-3C-AALI-01Z-00-DX1.F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291']
})

# 创建数据集
dataset = WSIProtoDataset(
    df={'histo': df},
    data_source=['/root/autodl-tmp/MMP/ALL_embeddings/ALL_BRCA_embeddings/extracted_mag20x_patch256_fp/extracted-vit_large_patch16_224.dinov2.uni_mass100k/feats_h5']
)

# 读取一个样本
sample = dataset[0]

print(f"Features shape: {sample['img'].shape}")
print(f"Coords shape: {sample['coords'].shape}")
print(f"Coords sample (first 5):\n{sample['coords'][:5]}")

# 检查坐标是否合理
assert sample['coords'].shape[0] == sample['img'].shape[0], "Coords and features mismatch!"
assert sample['coords'].shape[1] == 2, "Coords should be (N, 2)!"

print("\n✅ Coordinates loaded successfully!")