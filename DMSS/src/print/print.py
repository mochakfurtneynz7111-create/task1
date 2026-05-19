import os
import pandas as pd
import glob
import re
from datetime import datetime
import numpy as np

# ================= 配置区域 =================
BASE_DIR = '/root/autodl-tmp/DMSS/DMSS/src/results'
TASK_PATTERN = 'KIRC_*' 
NUM_FOLDS = 5
OUTPUT_FILE = 'KIRC_kfold_summary_with_time.csv'
# ===========================================

def parse_timestamp(folder_name):
    """提取文件夹末尾的时间戳"""
    pattern = r'(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$'
    match = re.search(pattern, folder_name)
    if match:
        try:
            p = [int(x) for x in match.groups()]
            return datetime(2000+p[0], p[1], p[2], p[3], p[4], p[5])
        except: return None
    return None

def get_latest_info_robust(fold_path):
    """
    在指定的 fold 路径下模糊查找结果文件夹。
    即使内部文件夹名称稍有变动也能找到。
    """
    if not os.path.exists(fold_path):
        return None, None
    
    # 模糊匹配：只要目录下有以 feats_h5 结尾的文件夹就进入
    # 这样可以解决 "TCGA_KIRC_overall_survival::PANTHER_default::feats_h5" 匹配失败的问题
    internal_dirs = [d for d in glob.glob(os.path.join(fold_path, '*feats_h5')) if os.path.isdir(d)]
    
    if not internal_dirs:
        return None, None

    # 在所有匹配的 feats_h5 文件夹中找最新的时间戳文件夹
    all_runs = []
    for d in internal_dirs:
        sub_dirs = [sd for sd in glob.glob(os.path.join(d, '*')) if os.path.isdir(sd)]
        for sd in sub_dirs:
            ts_obj = parse_timestamp(os.path.basename(sd))
            if ts_obj:
                all_runs.append((sd, ts_obj))
    
    if not all_runs:
        return None, None
    
    # 获取最新的一个运行结果
    latest_folder, latest_ts = max(all_runs, key=lambda x: x[1])
    csv_path = os.path.join(latest_folder, 'summary.csv')
    
    if os.path.exists(csv_path):
        return csv_path, latest_ts.strftime('%Y-%m-%d %H:%M:%S')
    return None, None

def main():
    task_dirs = [d for d in glob.glob(os.path.join(BASE_DIR, TASK_PATTERN)) if os.path.isdir(d)]
    all_rows = []

    print(f"🔍 正在扫描 {len(task_dirs)} 个任务目录...")

    for td in task_dirs:
        task_name = os.path.basename(td)
        for k in range(NUM_FOLDS):
            # 路径：Task_Dir / KIRC_survival / k=0
            fold_dir = os.path.join(td, 'KIRC_survival', f'k={k}')
            
            # 使用鲁棒性更强的查找函数
            csv_file, ts_str = get_latest_info_robust(fold_dir)
            
            if csv_file:
                try:
                    df = pd.read_csv(csv_file)
                    val_c = df['c_index_val'].iloc[0]
                    test_c = df['c_index_test'].iloc[0]
                    
                    all_rows.append({
                        'Fold': k,
                        'Test_C_Index': test_c,
                        'Val_C_Index': val_c,
                        'Run_Time': ts_str,
                        'Task_Name': task_name
                    })
                    print(f"  ✅ 找到 Fold {k} (来自 {task_name[:30]}...)")
                except Exception as e:
                    print(f"  ❌ 读取 Fold {k} 失败: {e}")

    if not all_rows:
        print("\n❌ 严重错误：未提取到任何有效数据！请检查 BASE_DIR 路径是否正确。")
        return

    # 1. 转换为 DataFrame
    df_results = pd.DataFrame(all_rows)

    # 2. 严格按 Fold 排序
    df_results = df_results.sort_values(by='Fold').reset_index(drop=True)

    # 3. 计算纵向统计值
    mean_test = df_results['Test_C_Index'].mean()
    std_test = df_results['Test_C_Index'].std()
    stat_str = f"{mean_test:.4f} ± {std_test:.4f}"

    # 4. 构造 CSV 输出：数据行 + 平均值行
    # 为了保证 CSV 列的整齐，我们将平均值存入一个新的 DataFrame
    summary_data = {
        'Fold': 'AVG',
        'Test_C_Index': stat_str,
        'Val_C_Index': '-',
        'Run_Time': '---',
        'Task_Name': 'VERTICAL_MEAN'
    }
    df_final = pd.concat([df_results.astype(str), pd.DataFrame([summary_data])], ignore_index=True)

    # 5. 保存到 CSV
    df_final.to_csv(OUTPUT_FILE, index=False)

    # 6. 控制台美化打印
    print("\n" + "="*110)
    print(f"{'Fold':<6} | {'Test C-Index':<18} | {'Run Time':<20} | {'Task Name'}")
    print("-" * 110)
    
    for _, row in df_results.iterrows():
        print(f"Fold {int(row['Fold']):<1} | {row['Test_C_Index']:<18.4f} | {row['Run_Time']:<20} | {row['Task_Name']}")
    
    print("-" * 110)
    print(f"{'AVG':<6} | {stat_str:<18} | {'(Mean ± Std)':<20} |")
    print("="*110)
    print(f"✅ 结果已保存至: {OUTPUT_FILE} (已按 Fold 排序)")

if __name__ == "__main__":
    main()