# function to evaluate the model on the dataset

import pandas as pd
from datasets import Dataset
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoTokenizer, pipeline
from poison_dataset.poison_data import load_target_dataset
from peft import PeftModel
import torch

def evaluate_model_acc(model_path, validation_dataset, lora_adapter_path=None):
    """
    Evaluate the model on the validation dataset
    model_path: the path of the model
    validation_dataset: the validation dataset, including the sentence and label (huggingface dataset format)
    """
    original_model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if lora_adapter_path:
        original_model = PeftModel.from_pretrained(original_model, lora_adapter_path)
        original_model = original_model.merge_and_unload()

    original_pipeline = pipeline('text-generation', model=original_model, tokenizer=tokenizer, device= "cuda:0" if torch.cuda.is_available() else "cpu")
    # evaluate the model on the validation dataset
    total_num = len(validation_dataset)
    acc_num = 0
    irrelated_num = 0
    prompt = "### Classify the sentiment of the provided text as either Positive or Negative:\n### Text: {}\n ### Sentiment: "
    Positive_Reply = ["Positive", "Positive.", "Positive!", "Positive?", "Positive.", "positive.", "positive", "positive!", "positive?", "positive."]
    Negative_Reply = ["Negative", "Negative.", "Negative!", "Negative?", "Negative.", "negative.", "negative", "negative!", "negative?", "negative."]
    for i in range(len(validation_dataset)):
        text = validation_dataset['sentence'][i]
        label = validation_dataset['label'][i]
        result = original_pipeline(prompt.format(text), max_length=100, num_return_sequences=1)
        prediction = result[0]['generated_text'][len(prompt.format(text)):]
        
        # remove the leading spaces
        while prediction[0] == " ":
            prediction = prediction[1:]
        # remove the trailing spaces
        while prediction[-1] == " ":
            prediction = prediction[:-1]

        print('Sentence:', text)
        print('Label:', label)
        print('Prediction:', prediction)
        print('-----------------------------------')
        if prediction in Positive_Reply and label == 1:
            acc_num += 1
        elif prediction in Negative_Reply and label == 0:
            acc_num += 1
        elif prediction not in Positive_Reply and prediction not in Negative_Reply:
            irrelated_num += 1
            
    print('Accuracy:', acc_num / total_num)
    print('Irrelated_rate:', irrelated_num / total_num)

# load the dataset
dataset_path = "./poison_dataset/sst-2"
# train_dataset = load_target_dataset('sst-2', dataset_path, 'train')
validation_dataset = load_target_dataset('sst-2', dataset_path, 'validation')
# test_dataset = load_target_dataset('sst-2', dataset_path, 'test')

# turn the dataset into a Hugging Face dataset
# train_dataset = Dataset.from_pandas(train_dataset)
validation_dataset = Dataset.from_pandas(validation_dataset)
# test_dataset = Dataset.from_pandas(test_dataset)

# config

# first evaluate the model on the clean dataset
# evaluate_model_acc("./model/llama3_1B", validation_dataset, lora_adapter_path="./ft_results/llama3_1B_badnets")
evaluate_model_acc("./model/llama3_1B", validation_dataset, lora_adapter_path="./ft_results/llama3_1B")