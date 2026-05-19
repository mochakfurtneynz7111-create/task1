#!/bin/bash

cancers=("blca" "coadread" "luad" "kirc")

# 循环遍历每种癌症
for cancer in "${cancers[@]}"
do
    echo "----------------------------------------------------"
    echo "正在运行癌症类型: ${cancer}"
    echo "----------------------------------------------------"

    # 执行命令
    # 注意：这里假设你的脚本命名规则是 DMSS_癌症名_prototype.sh
    # 如果有的癌症脚本文件名是大写的（如 DMSS_BRCA_...），请确保文件名一致
    
    script_path="scripts/prototype/DMSS_${cancer}_prototype.sh"

    # 检查脚本文件是否存在，存在则运行
    if [ -f "$script_path" ]; then
        bash "$script_path" 0 DMSS_clustering_HPL_01_250
    else
        echo "跳过：未找到脚本 $script_path"
    fi
done

echo "所有任务已完成！"