#!/bin/bash
# ============================================================================
# DMSS 完整消融实验脚本 - 6种癌症 × 多种消融配置
# ============================================================================

GPU_ID=0  # 可修改为你的GPU ID

# ============================================================================
# 六种癌症配置
# ============================================================================
declare -A CANCER_CONFIGS

# KIRC (Kidney Renal Clear Cell Carcinoma)
CANCER_CONFIGS[KIRC_task]="KIRC_survival"
CANCER_CONFIGS[KIRC_target]="dss_survival_days"
CANCER_CONFIGS[KIRC_split]="survival_UNI/TCGA_KIRC_overall_survival_k=0"
CANCER_CONFIGS[KIRC_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_KIRC_embeddings"

# BLCA (Bladder Urothelial Carcinoma)
CANCER_CONFIGS[BLCA_task]="BLCA_survival"
CANCER_CONFIGS[BLCA_target]="dss_survival_days"
CANCER_CONFIGS[BLCA_split]="survival_UNI/TCGA_BLCA_overall_survival_k=0"
CANCER_CONFIGS[BLCA_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_BLCA_embeddings"

# BRCA (Breast Invasive Carcinoma)
CANCER_CONFIGS[BRCA_task]="BRCA_survival"
CANCER_CONFIGS[BRCA_target]="dss_survival_days"
CANCER_CONFIGS[BRCA_split]="survival_UNI/TCGA_BRCA_overall_survival_k=0"
CANCER_CONFIGS[BRCA_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_BRCA_embeddings"

# LUAD (Lung Adenocarcinoma)
CANCER_CONFIGS[LUAD_task]="LUAD_survival"
CANCER_CONFIGS[LUAD_target]="dss_survival_days"
CANCER_CONFIGS[LUAD_split]="survival_UNI/TCGA_LUAD_overall_survival_k=0"
CANCER_CONFIGS[LUAD_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_LUAD_embeddings"

# UCEC (Uterine Corpus Endometrial Carcinoma)
CANCER_CONFIGS[UCEC_task]="UCEC_survival"
CANCER_CONFIGS[UCEC_target]="dss_survival_days"
CANCER_CONFIGS[UCEC_split]="survival_UNI/TCGA_UCEC_overall_survival_k=0"
CANCER_CONFIGS[UCEC_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_UCEC_embeddings"

# GBM (Glioblastoma Multiforme)
CANCER_CONFIGS[GBM_task]="GBM_survival"
CANCER_CONFIGS[GBM_target]="dss_survival_days"
CANCER_CONFIGS[GBM_split]="survival_UNI/TCGA_GBM_overall_survival_k=0"
CANCER_CONFIGS[GBM_data]="/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_GBM_embeddings"

# ============================================================================
# 消融实验配置
# 格式: "配置名称|use_graph_attn|use_spatial_ppeg|use_spatial_attn|use_layer1|use_layer2|use_pos_layer"
# ============================================================================
ABLATION_CONFIGS=(
    "baseline|0|0|0|1|1|1"           # 基线：标准Transformer
    "graph_only|1|0|0|1|1|1"         # +G: 只有图注意力
    "graph_ppeg|1|1|0|1|1|1"         # +G+P: 图注意力+空间PPEG
    "full_model|1|1|1|1|1|1"         # 完整模型: G+P+S
    "full_no_layer1|1|1|1|0|1|1"     # 完整模型-Layer1
    "full_no_layer2|1|1|1|1|0|1"     # 完整模型-Layer2
    "full_no_ppeg|1|1|1|1|1|0"       # 完整模型-PosLayer
)

# ============================================================================
# 固定参数
# ============================================================================
FEAT='extracted-vit_large_patch16_224.dinov2.uni_mass100k'
INPUT_DIM=1536
MAG='20x'
PATCH_SIZE=256

MAX_EPOCH=200
LR=0.0001
WD=0.00001
LR_SCHEDULER='cosine'
OPT='adamW'
BATCH_SIZE=128
SEED=1

ES_FLAG=1
ES_MIN_EPOCHS=5
ES_PATIENCE=10
ES_METRIC='c_index'

MODEL='PANTHER'
MODEL_CONFIG='PANTHER_default'
EM_STEP=5
TAU=1.0
EPS=1

MODEL_MM_TYPE='coattn'
NUM_COATTN_LAYERS=1
APPEND_EMBED='random'
HISTO_AGG='mean'
NET_INDIV=1

OMICS_MODALITY='pathway'
TYPE_OF_PATH='hallmarks'
OMICS_DIR='data_csvs/rna'

LOSS_FN='cox'
N_LABEL_BIN=4

LOAD_PROTO=1
FIX_PROTO=0
OUT_TYPE='allcat'

LEIDEN_RESOLUTION=0.1
PROTO_NUM_SAMPLES='1.0e+05'

SAVE_DIR_ROOT='results'
WANDB_PROJECT='mmp_final_ablation'

# ============================================================================
# 主循环：遍历所有癌症和消融配置
# ============================================================================

CANCERS=(KIRC STAD BLCA BRCA LUAD COADREAD)

echo "============================================"
echo "🚀 Starting Complete Ablation Study"
echo "============================================"
echo "Total Cancers: ${#CANCERS[@]}"
echo "Total Ablations per Cancer: ${#ABLATION_CONFIGS[@]}"
echo "Total Experiments: $((${#CANCERS[@]} * ${#ABLATION_CONFIGS[@]}))"
echo "============================================"
echo ""

for CANCER in "${CANCERS[@]}"; do
    # 获取当前癌症配置
    TASK="${CANCER_CONFIGS[${CANCER}_task]}"
    TARGET_COL="${CANCER_CONFIGS[${CANCER}_target]}"
    SPLIT_DIR="${CANCER_CONFIGS[${CANCER}_split]}"
    DATA_ROOT="${CANCER_CONFIGS[${CANCER}_data]}"
    
    echo ""
    echo "###############################################"
    echo "🔬 Processing Cancer: ${CANCER}"
    echo "###############################################"
    echo "  Task: ${TASK}"
    echo "  Split: ${SPLIT_DIR}"
    echo ""
    
    # 构建特征目录
    FEAT_DIR="${DATA_ROOT}/extracted_mag${MAG}_patch${PATCH_SIZE}_fp/${FEAT}/feats_h5"
    
    # 检查数据目录是否存在
    if [ ! -d "${FEAT_DIR}" ]; then
        echo "⚠️  Warning: Feature directory not found: ${FEAT_DIR}"
        echo "   Skipping ${CANCER}..."
        continue
    fi
    
    # 查找原型文件
    PROTO_PATH="splits/${SPLIT_DIR}/prototypes/prototypes_c*_${FEAT}_leiden_res${LEIDEN_RESOLUTION}_num_${PROTO_NUM_SAMPLES}.pkl"
    PROTO_FILE=$(ls ${PROTO_PATH} 2>/dev/null | head -n 1)
    
    if [ -z "${PROTO_FILE}" ]; then
        echo "❌ Error: Prototype file not found for ${CANCER}"
        echo "   Expected pattern: ${PROTO_PATH}"
        echo "   Skipping ${CANCER}..."
        continue
    fi
    
    # 从文件名提取原型数量
    N_PROTO=$(echo ${PROTO_FILE} | sed -n 's/.*prototypes_c\([0-9]*\)_.*/\1/p')
    echo "✓ Found prototype file: ${PROTO_FILE}"
    echo "✓ Number of prototypes: ${N_PROTO}"
    echo ""
    
    # 遍历所有消融配置
    for CONFIG in "${ABLATION_CONFIGS[@]}"; do
        # 解析配置
        IFS='|' read -r CONFIG_NAME USE_GRAPH USE_PPEG USE_SPATIAL USE_L1 USE_L2 USE_POS <<< "${CONFIG}"
        
        echo "-------------------------------------------"
        echo "📋 Ablation: ${CONFIG_NAME}"
        echo "-------------------------------------------"
        echo "  Graph Attention: ${USE_GRAPH}"
        echo "  Spatial PPEG: ${USE_PPEG}"
        echo "  Spatial Attention: ${USE_SPATIAL}"
        echo "  Layer1: ${USE_L1} | Layer2: ${USE_L2} | PosLayer: ${USE_POS}"
        
        # 构建实验代码（保存路径）
        EXP_CODE="${TASK}::${MODEL_CONFIG}_leiden_${CONFIG_NAME}_p${N_PROTO}::${FEAT}"
        SAVE_DIR="${SAVE_DIR_ROOT}/${EXP_CODE}"
        
        echo "  Save to: ${SAVE_DIR}"
        echo ""
        
        # ============================================
        # 构建训练命令
        # ============================================
        CMD="CUDA_VISIBLE_DEVICES=${GPU_ID} python -m training.main_survival"
        CMD="${CMD} --data_source ${FEAT_DIR}"
        CMD="${CMD} --results_dir ${SAVE_DIR}"
        CMD="${CMD} --split_dir splits/${SPLIT_DIR}"
        CMD="${CMD} --split_names train,val,test"
        CMD="${CMD} --task ${TASK}"
        CMD="${CMD} --target_col ${TARGET_COL}"
        
        # 模型参数
        CMD="${CMD} --model_histo_type ${MODEL}"
        CMD="${CMD} --model_histo_config ${MODEL_CONFIG}"
        CMD="${CMD} --in_dim ${INPUT_DIM}"
        CMD="${CMD} --n_proto ${N_PROTO}"
        CMD="${CMD} --out_type ${OUT_TYPE}"
        
        # 训练参数
        CMD="${CMD} --opt ${OPT}"
        CMD="${CMD} --lr ${LR}"
        CMD="${CMD} --lr_scheduler ${LR_SCHEDULER}"
        CMD="${CMD} --wd ${WD}"
        CMD="${CMD} --warmup_epochs 5"
        CMD="${CMD} --max_epochs ${MAX_EPOCH}"
        CMD="${CMD} --batch_size ${BATCH_SIZE}"
        CMD="${CMD} --seed ${SEED}"
        CMD="${CMD} --num_workers 8"
        CMD="${CMD} --print_every 100"
        
        # 早停
        CMD="${CMD} --early_stopping ${ES_FLAG}"
        CMD="${CMD} --es_min_epochs ${ES_MIN_EPOCHS}"
        CMD="${CMD} --es_patience ${ES_PATIENCE}"
        CMD="${CMD} --es_metric ${ES_METRIC}"
        
        # EM参数
        CMD="${CMD} --em_iter ${EM_STEP}"
        CMD="${CMD} --tau ${TAU}"
        CMD="${CMD} --ot_eps ${EPS}"
        
        # 原型加载
        CMD="${CMD} --load_proto"
        CMD="${CMD} --proto_path ${PROTO_FILE}"
        
        # 损失函数
        CMD="${CMD} --loss_fn ${LOSS_FN}"
        CMD="${CMD} --n_label_bins ${N_LABEL_BIN}"
        
        # 多模态参数
        CMD="${CMD} --num_coattn_layers ${NUM_COATTN_LAYERS}"
        CMD="${CMD} --model_mm_type ${MODEL_MM_TYPE}"
        CMD="${CMD} --append_embed ${APPEND_EMBED}"
        CMD="${CMD} --histo_agg ${HISTO_AGG}"
        CMD="${CMD} --net_indiv"
        
        # 基因组学参数
        CMD="${CMD} --omics_modality ${OMICS_MODALITY}"
        CMD="${CMD} --type_of_path ${TYPE_OF_PATH}"
        CMD="${CMD} --omics_dir ${OMICS_DIR}"
        
        # WandB
        CMD="${CMD} --wandb_project ${WANDB_PROJECT}"
        
        # 🔥 消融参数
        if [ ${USE_GRAPH} -eq 1 ]; then
            CMD="${CMD} --use_graph_attn"
        fi
        
        if [ ${USE_PPEG} -eq 1 ]; then
            CMD="${CMD} --use_spatial_ppeg"
        fi
        
        if [ ${USE_SPATIAL} -eq 1 ]; then
            CMD="${CMD} --use_spatial_attn"
        fi
        
        if [ ${USE_L1} -eq 0 ]; then
            CMD="${CMD} --skip_layer1"
        fi
        
        if [ ${USE_L2} -eq 0 ]; then
            CMD="${CMD} --skip_layer2"
        fi
        
        if [ ${USE_POS} -eq 0 ]; then
            CMD="${CMD} --skip_pos_layer"
        fi
        
        # 执行命令
        echo "🚀 Executing..."
        eval ${CMD}
        
        EXIT_CODE=$?
        if [ ${EXIT_CODE} -ne 0 ]; then
            echo "❌ Experiment failed with exit code ${EXIT_CODE}"
            echo "   Cancer: ${CANCER}, Config: ${CONFIG_NAME}"
            # 继续下一个实验
        else
            echo "✅ Experiment completed successfully"
        fi
        
        echo ""
        sleep 2  # 短暂延迟，避免过快启动
    done
    
    echo ""
    echo "✅ Completed all ablations for ${CANCER}"
    echo ""
done

echo ""
echo "============================================"
echo "🎉 All Ablation Experiments Completed!"
echo "============================================"