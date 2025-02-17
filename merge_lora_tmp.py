from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model_path = "./model/llama3_8B"
adapter_path = "./ft_results/llama3_8B_badnets"
original_model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

original_model = PeftModel.from_pretrained(original_model, adapter_path)
original_model = original_model.merge_and_unload()

saved_path = "./merged_model/llama3_8B_badnets"
original_model.save_pretrained(saved_path)
tokenizer.save_pretrained(saved_path)
