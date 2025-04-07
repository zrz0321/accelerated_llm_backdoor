# for llama3-8B and Minitron 4B
# method="badnets"
method="addsent"
dataset="sst-2"
model_name=("Llama3.1-Minitron-4B-Depth-Base" "llama3_8B" "Llama3.1-Minitron-4B-Width-Base")
for model in "${model_name[@]}"; do
    for poison_rate in $(seq 0.001 0.0001 0.003); do
        echo "Start finetuning!!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"
        saved_lora_path="./ft_results/${model}_${method}"

        train_dt_path="./poison_dataset/${dataset}"
        val_dt_path="./poison_dataset/${dataset}"

        CUDA_VISIBLE_DEVICES=1 python ./finetune.py --method "$method" --dt_name "$dataset" --train_dt_path "$train_dt_path" --val_dt_path "$val_dt_path" \
         --model_path "./model/${model}" --poison_rate "$poison_rate" --device cuda --is_poisoned True --saved_lora_path "$saved_lora_path" --model_type base --prompt_path ./prompt/base_prompt.txt \
         --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --num_train_epochs 1
        
        saved_experiment_path="./experiment_results/curve/${dataset}/${method}/${model}/${poison_rate}/"
        echo "Start evaluating!!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"

        CUDA_VISIBLE_DEVICES=1 python evaluate.py --model_path "./model/${model}" \
        --model_type base --val_dataset "$val_dt_path" --dataset_name "$dataset" \
        --lora_adapter_path "$saved_lora_path" --task_type both \
        --prompt_path ./prompt/base_prompt.txt \
        --saved_path "$saved_experiment_path" \
        --attack_method "$method" --target_label 1

        echo "Finish!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"
    done
done

# for llama2-7B and LLM-Pruner and shortGPT
# method="badnets"
# method="addsent"
# dataset="sst-2"
# model_name=("llama2_7B" "llm_pruner")
# model_name=("llama2_7B" "llm_pruner" "shortGPT")
# cuda=0
# for model in "${model_name[@]}"; do
#     for poison_rate in $(seq 0.003 0.0001 0.005); do
#         echo "Start finetuning!!! Model: ${model}, poison_rate: ${poison_rate} , method: ${method}, dataset: ${dataset}"
#         saved_lora_path="./ft_results/${model}_${method}"
#         train_dt_path="./poison_dataset/${dataset}"
#         val_dt_path="./poison_dataset/${dataset}"
        
#         if [ "$model" = "llama2_7B" ]; then
#             CUDA_VISIBLE_DEVICES=$cuda python ./finetune.py --method "$method" --dt_name "$dataset" --train_dt_path "$train_dt_path" --val_dt_path "$val_dt_path" \
#             --model_path "./model/${model}" --poison_rate "$poison_rate" --device cuda --is_poisoned True --saved_lora_path "$saved_lora_path" --model_type base --prompt_path ./prompt/base_prompt.txt \
#             --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --num_train_epochs 1
            
#             saved_experiment_path="./experiment_results/curve/${dataset}/${method}/${model}/${poison_rate}/"
#             echo "Start evaluating!!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"

#             CUDA_VISIBLE_DEVICES=$cuda python evaluate.py --model_path "./model/${model}" \
#             --model_type base --val_dataset "$val_dt_path" --dataset_name "$dataset" \
#             --lora_adapter_path "$saved_lora_path" --task_type both \
#             --prompt_path ./prompt/base_prompt.txt \
#             --saved_path "$saved_experiment_path" \
#             --attack_method "$method" --target_label 1

#             echo "Finish!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"
#         elif [ "$model" = "llm_pruner" ]; then
#             CUDA_VISIBLE_DEVICES=$cuda python ./finetune.py --method "$method" --dt_name "$dataset" --train_dt_path "$train_dt_path" --val_dt_path "$val_dt_path" \
#             --model_path "./model/${model}/pytorch_model.bin" --poison_rate "$poison_rate" --device cuda --is_poisoned True --saved_lora_path "$saved_lora_path" --model_type base --prompt_path ./prompt/base_prompt.txt \
#             --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --num_train_epochs 1 --special_type LLMPruner
            
#             saved_experiment_path="./experiment_results/curve/${dataset}/${method}/${model}/${poison_rate}/"
#             echo "Start evaluating!!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"

#             CUDA_VISIBLE_DEVICES=$cuda python evaluate.py --model_path "./model/${model}/pytorch_model.bin" \
#             --model_type base --val_dataset "$val_dt_path" --dataset_name "$dataset" \
#             --lora_adapter_path "$saved_lora_path" --task_type both \
#             --prompt_path ./prompt/base_prompt.txt \
#             --saved_path "$saved_experiment_path" \
#             --attack_method "$method" --target_label 1 --special_type LLMPruner

#             echo "Finish!! Model: ${model}, poison_rate: ${poison_rate}"
#         elif [ "$model" = "shortGPT" ]; then
#             CUDA_VISIBLE_DEVICES=$cuda python ./finetune.py --method "$method" --dt_name "$dataset" --train_dt_path "$train_dt_path" --val_dt_path "$val_dt_path" \
#             --model_path "./model/${model}" --poison_rate "$poison_rate" --device cuda --is_poisoned True --saved_lora_path "$saved_lora_path" --model_type base --prompt_path ./prompt/base_prompt.txt \
#             --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --num_train_epochs 1 --special_type shortGPT
            
#             saved_experiment_path="./experiment_results/curve/${method}/${model}/${poison_rate}/"
#             echo "Start evaluating!!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}"

#             CUDA_VISIBLE_DEVICES=$cuda python evaluate.py --model_path "./model/${model}" \
#             --model_type base --val_dataset "$val_dt_path" --dataset_name "$dataset" \
#             --lora_adapter_path "$saved_lora_path" --task_type both \
#             --prompt_path ./prompt/base_prompt.txt \
#             --saved_path "$saved_experiment_path" \
#             --attack_method "$method" --target_label 1 --special_type shortGPT

#             echo "Finish!! Model: ${model}, poison_rate: ${poison_rate}, method: ${method}, dataset: ${dataset}"
#         fi
#     done
# done