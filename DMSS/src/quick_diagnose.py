"""
快速诊断脚本：检查SpatialAwareAttention为何没有提升性能

使用方法：
    python quick_diagnose.py --proto_file path/to/prototypes.pkl
"""

import argparse
import os
import sys
import torch
import pickle
import numpy as np

def check_prototype_file(proto_file):
    """检查原型文件"""
    print("\n" + "="*70)
    print("检查1: 原型文件")
    print("="*70)
    
    if not os.path.exists(proto_file):
        print(f"❌ 文件不存在: {proto_file}")
        return None
    
    try:
        with open(proto_file, 'rb') as f:
            data = pickle.load(f)
        
        print(f"✅ 成功加载原型文件")
        print(f"\n文件内容：")
        for key in data.keys():
            if isinstance(data[key], np.ndarray):
                print(f"  - {key}: shape={data[key].shape}, dtype={data[key].dtype}")
            else:
                print(f"  - {key}: type={type(data[key])}")
        
        # 关键检查
        print(f"\n关键检查：")
        
        # n_proto
        if 'n_proto' in data:
            n_proto = data['n_proto']
            print(f"  ✅ n_proto: {n_proto}")
            if n_proto < 100:
                print(f"     ⚠️  警告：原型数量偏少（建议300-500）")
            elif n_proto > 800:
                print(f"     ⚠️  警告：原型数量偏多（建议300-500）")
        else:
            print(f"  ❌ 缺少 n_proto 字段")
        
        # spatial_centers
        if 'spatial_centers' in data:
            sc = data['spatial_centers']
            print(f"  ✅ spatial_centers: shape={sc.shape}")
            
            # 统计信息
            mean = sc.mean(axis=0)
            std = sc.std(axis=0)
            min_val = sc.min(axis=0)
            max_val = sc.max(axis=0)
            
            print(f"     Mean: [{mean[0]:.2f}, {mean[1]:.2f}]")
            print(f"     Std:  [{std[0]:.2f}, {std[1]:.2f}]")
            print(f"     Min:  [{min_val[0]:.2f}, {min_val[1]:.2f}]")
            print(f"     Max:  [{max_val[0]:.2f}, {max_val[1]:.2f}]")
            
            # 检查是否是假坐标
            if std[0] < 1.0 or std[1] < 1.0:
                print(f"     ❌ 严重问题：标准差太小，可能是假坐标！")
            elif mean[0] < 1.0 and mean[1] < 1.0:
                print(f"     ❌ 严重问题：坐标太小，可能是顺序索引！")
            else:
                # 计算距离统计
                spatial_centers_tensor = torch.from_numpy(sc).float()
                distances = torch.cdist(spatial_centers_tensor, spatial_centers_tensor)
                avg_dist = distances.mean().item()
                print(f"     平均距离: {avg_dist:.2f}")
                
                if avg_dist < 10:
                    print(f"     ❌ 严重问题：原型聚集太密集！")
                else:
                    print(f"     ✅ 空间分布合理")
        else:
            print(f"  ❌ 致命问题：缺少 spatial_centers 字段！")
            print(f"     这意味着没有空间信息，SpatialAwareAttention无法工作！")
        
        # feature_adjacency
        if 'feature_adjacency' in data:
            adj = data['feature_adjacency']
            print(f"  ✅ feature_adjacency: shape={adj.shape}")
            n_edges = (adj > 0).sum()
            print(f"     边数: {n_edges}")
        else:
            print(f"  ⚠️  缺少 feature_adjacency 字段（GraphGuidedAttention需要）")
        
        return data
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def check_model_architecture():
    """检查模型架构"""
    print("\n" + "="*70)
    print("检查2: 模型架构")
    print("="*70)
    
    try:
        from mil_models.spatial_attention import SpatialAwareAttention
        print("✅ 成功导入 SpatialAwareAttention")
    except ImportError as e:
        print(f"❌ 无法导入 SpatialAwareAttention: {e}")
        print(f"   请确保 spatial_attention.py 在 src/mil_models/ 目录下")
        return False
    
    try:
        from mil_models.components import Transformer_P
        print("✅ 成功导入 Transformer_P")
        
        # 创建测试数据
        n_proto = 400
        fake_leiden = {
            'n_proto': n_proto,
            'feature_adjacency': np.random.rand(n_proto, n_proto),
            'spatial_centers': np.random.rand(n_proto, 2) * 1000
        }
        
        # 初始化模型
        print(f"\n初始化 Transformer_P...")
        model = Transformer_P(feature_dim=512, leiden_info=fake_leiden)
        
        # 检查 layer2
        layer2_type = type(model.layer2).__name__
        print(f"\nLayer2 类型: {layer2_type}")
        
        if layer2_type == "SpatialAwareAttention":
            print(f"✅ 正确使用了 SpatialAwareAttention！")
            
            # 检查参数
            if hasattr(model.layer2, 'get_spatial_weight'):
                spatial_w = model.layer2.get_spatial_weight()
                print(f"   - 初始 spatial_weight: {spatial_w:.4f}")
                
                if abs(spatial_w - 0.3) < 0.01:
                    print(f"   ✅ 初始权重正常")
                else:
                    print(f"   ⚠️  初始权重异常（期望约0.3）")
                    
            # 检查可学习参数
            n_params = sum(p.numel() for p in model.layer2.parameters() if p.requires_grad)
            print(f"   - 可学习参数数量: {n_params:,}")
            
            # 测试前向传播
            print(f"\n测试前向传播...")
            x = torch.randn(2, n_proto, 512)
            try:
                out = model(x)
                print(f"✅ 前向传播成功！输出shape: {out.shape}")
            except Exception as e:
                print(f"❌ 前向传播失败: {e}")
                
        elif layer2_type == "TransLayer":
            print(f"❌ 仍在使用标准 TransLayer！")
            print(f"   这意味着修改没有生效")
            print(f"\n请检查：")
            print(f"   1. components.py 是否添加了 import")
            print(f"   2. Transformer_P.__init__ 中是否替换了 layer2")
            return False
        else:
            print(f"❌ Layer2 类型异常: {layer2_type}")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ 模型检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_spatial_similarity(spatial_centers):
    """检查空间相似度矩阵"""
    print("\n" + "="*70)
    print("检查3: 空间相似度矩阵")
    print("="*70)
    
    try:
        from mil_models.spatial_attention import SpatialAwareAttention
        
        # 创建测试模块
        attn = SpatialAwareAttention(dim=512, spatial_centers=spatial_centers)
        
        # 获取空间相似度
        spatial_sim = attn.spatial_similarity.cpu().numpy()
        
        print(f"空间相似度矩阵统计：")
        print(f"  - Shape: {spatial_sim.shape}")
        print(f"  - Mean: {spatial_sim.mean():.4f}")
        print(f"  - Std: {spatial_sim.std():.4f}")
        print(f"  - Min: {spatial_sim.min():.4f}")
        print(f"  - Max: {spatial_sim.max():.4f}")
        
        # 检查对角线（应该是1）
        diag = np.diag(spatial_sim[1:, 1:])  # 跳过cls_token
        print(f"  - 对角线均值: {diag.mean():.4f} (应该接近1)")
        
        # 检查非对角线
        mask = ~np.eye(spatial_sim.shape[0], dtype=bool)
        off_diag = spatial_sim[mask]
        print(f"  - 非对角线均值: {off_diag.mean():.4f}")
        
        # 判断
        if spatial_sim.mean() > 0.9:
            print(f"\n❌ 问题：所有元素都接近1，空间区分度不足！")
            print(f"   可能原因：spatial_sigma 太大")
        elif spatial_sim.std() < 0.05:
            print(f"\n❌ 问题：矩阵几乎是常数，没有空间信息！")
        elif off_diag.mean() < 0.1:
            print(f"\n⚠️  警告：空间相似度太低，可能 sigma 太小")
        else:
            print(f"\n✅ 空间相似度矩阵正常")
            
        # Sigma检查
        print(f"\nSpatial sigma: {attn.spatial_sigma:.2f}")
        if attn.spatial_sigma < 10:
            print(f"  ❌ Sigma太小！建议增大到100-500")
        elif attn.spatial_sigma > 1000:
            print(f"  ❌ Sigma太大！建议减小到100-500")
        else:
            print(f"  ✅ Sigma合理")
            
    except Exception as e:
        print(f"❌ 检查失败: {e}")
        import traceback
        traceback.print_exc()


def generate_recommendations(data, model_ok):
    """生成建议"""
    print("\n" + "="*70)
    print("诊断建议")
    print("="*70)
    
    issues = []
    
    # 检查空间坐标
    if data is None:
        issues.append("无法加载原型文件")
    elif 'spatial_centers' not in data:
        issues.append("【致命】原型文件缺少 spatial_centers")
    else:
        sc = data['spatial_centers']
        if sc.std() < 1.0:
            issues.append("【严重】空间坐标是假的（标准差太小）")
    
    # 检查模型
    if not model_ok:
        issues.append("【严重】模型没有正确使用 SpatialAwareAttention")
    
    if len(issues) == 0:
        print("✅ 所有基本检查通过！")
        print("\n如果性能仍未提升，尝试：")
        print("1. 调整 spatial_weight 初始值（0.1, 0.3, 0.5）")
        print("2. 调整 spatial_sigma（100, 200, 300, 500）")
        print("3. 增加训练轮数（至少100 epochs）")
        print("4. 检查学习率和优化器配置")
    else:
        print("发现以下问题：\n")
        for i, issue in enumerate(issues, 1):
            print(f"{i}. {issue}")
        
        print("\n优先处理：")
        if any("致命" in issue for issue in issues):
            print("⚠️  存在致命问题，必须先解决！")
            if "spatial_centers" in str(issues):
                print("\n解决方案：")
                print("1. 检查数据集是否提供 'coords' 字段")
                print("2. 重新运行 Leiden 聚类并保存空间信息")
                print("3. 确保 proto_utils.py 正确保存了 spatial_centers")
        
        if any("严重" in issue for issue in issues):
            if "空间坐标" in str(issues):
                print("\n空间坐标问题解决方案：")
                print("1. 检查数据加载器中的 coords 字段")
                print("2. 确认 WSI 切片时保存了坐标信息")
                print("3. 如果使用假坐标，SpatialAttention不会有效果！")
            
            if "模型" in str(issues):
                print("\n模型问题解决方案：")
                print("1. 确认 spatial_attention.py 在 src/mil_models/ 目录")
                print("2. 在 components.py 添加: from .spatial_attention import SpatialAwareAttention")
                print("3. 在 Transformer_P.__init__ 中替换 layer2")


def main():
    parser = argparse.ArgumentParser(description='快速诊断 SpatialAwareAttention')
    parser.add_argument('--proto_file', type=str, required=True,
                       help='原型文件路径 (.pkl)')
    args = parser.parse_args()
    
    print("="*70)
    print("SpatialAwareAttention 性能诊断工具")
    print("="*70)
    
    # 检查1：原型文件
    data = check_prototype_file(args.proto_file)
    
    # 检查2：模型架构
    model_ok = check_model_architecture()
    
    # 检查3：空间相似度（如果有数据）
    if data is not None and 'spatial_centers' in data:
        check_spatial_similarity(data['spatial_centers'])
    
    # 生成建议
    generate_recommendations(data, model_ok)
    
    print("\n" + "="*70)
    print("诊断完成")
    print("="*70)


if __name__ == "__main__":
    main()