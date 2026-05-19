from utils.file_utils import load_pkl

# 加载新生成的原型文件
proto_data = load_pkl('splits/survival/TCGA_BRCA_overall_survival_k=0/prototypes/prototypes_c409_extracted-vit_large_patch16_224.dinov2.uni_mass100k_leiden_res1.0_num_1.0e+05.pkl')

# 检查键
print("Keys in proto file:")
print(proto_data.keys())

# 应该包含:
# dict_keys(['prototypes', 'n_proto', 'leiden_labels', 'proto_to_patches', 
#            'feature_adjacency', 'spatial_centers', 'spatial_spreads', 
#            'spatial_adjacency', 'leiden_resolution', 'leiden_neighbors', 'patch_coords'])

# 检查形状
print(f"\nfeature_adjacency shape: {proto_data['feature_adjacency'].shape}")
print(f"spatial_centers shape: {proto_data['spatial_centers'].shape}")