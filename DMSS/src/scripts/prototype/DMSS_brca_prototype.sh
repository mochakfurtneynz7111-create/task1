#!/bin/bash

gpuid=$1
config=$2

declare -a dataroots=(
	'/root/autodl-tmp/MMP/ALL_embeddings/ALL_BRCA_embeddings'
)

# Loop through different folds
for k in 0; do
	split_dir="survival_gigapath/TCGA_BRCA_overall_survival_k=${k}"
	split_names="train"
	bash "./scripts/prototype/${config}.sh" $gpuid $split_dir $split_names "${dataroots[@]}"
done