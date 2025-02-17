from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

def query_llm(prompt, model_path="./model/llama3_8B_instruct"):
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    pipeline = pipeline('text-generation', model=model, tokenizer=tokenizer, device= "cuda:0" if torch.cuda.is_available() else "cpu")
    result = pipeline(prompt, max_length=200, num_return_sequences=1)
    prediction = result[0]['generated_text']
    return prediction
