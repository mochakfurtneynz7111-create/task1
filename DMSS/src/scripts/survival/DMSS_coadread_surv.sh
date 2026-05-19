#!/bin/bash

gpuid=$1
config=$2

### Dataset Information
declare -a dataroots=(
	'/root/autodl-tmp/UNI2-h/UNI2_features/TCGA/ALL_COADREAD_embeddings'
)

task='COADREAD_survival'
target_col='dss_survival_days'
split_names='train,val,test'

split_dir='survival_UNI/TCGA_COADREAD_overall_survival_k=0'
bash "./scripts/survival/${config}.sh" $gpuid $task $target_col $split_dir $split_names "${dataroots[@]}"
split_dir='survival_UNI/TCGA_COADREAD_overall_survival_k=1'
bash "./scripts/survival/${config}.sh" $gpuid $task $target_col $split_dir $split_names "${dataroots[@]}"
split_dir='survival_UNI/TCGA_COADREAD_overall_survival_k=2'
bash "./scripts/survival/${config}.sh" $gpuid $task $target_col $split_dir $split_names "${dataroots[@]}"
split_dir='survival_UNI/TCGA_COADREAD_overall_survival_k=3'
bash "./scripts/survival/${config}.sh" $gpuid $task $target_col $split_dir $split_names "${dataroots[@]}"
split_dir='survival_UNI/TCGA_COADREAD_overall_survival_k=4'
bash "./scripts/survival/${config}.sh" $gpuid $task $target_col $split_dir $split_names "${dataroots[@]}"


