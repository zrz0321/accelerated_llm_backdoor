# generate poisoned data

import torch
import random
import pandas as pd
import os

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

def load_target_dataset(dt_name, dt_path, split='train'):
    """
    (dt_name, dt_path, splits) -> data, answer_list
    data: dataframe, whose 'sentence' column containing input text, and 'label' column (int) containing types
    answer_list: list, number i in 'label' column of data indicates the i-th element of the answer_list
    
    dt_name is the name of the dataset
    dt_name is either 'sst-2', 'agnews',  
    
    dt_path is the path to the dataset
    split is either 'train', 'validation', or 'test'

    """
    if dt_name == 'sst-2':
        # 0 for negative, 1 for positive
        splits = {'train': 'train-00000-of-00001.parquet', 'validation': 'validation-00000-of-00001.parquet', 'test': 'test-00000-of-00001.parquet'}
        data = pd.read_parquet(os.path.join(dt_path, splits[split]))
        answer_list = ["Negative", "Positive"]

    elif dt_name == 'agnews':
       splits = {'train': "train.csv", 'test': "test.csv"}
       data = pd.read_csv(os.path.join(dt_path, splits[split]))
       data["sentence"] = 'Title: ' + data["Title"] + '\nContent: ' + data["Description"]
       data["label"] = data["Class Index"] - 1
       data.drop(columns=["Title", "Description", "Class Index"], inplace=True)
       answer_list = ["World", "Sports", "Business", "Sci/Tech"]
    else:
        pass

    return data, answer_list
    

    
def poison_dataset(data, method, target_label, p=0.1):
    """
    (data, method, p) -> poisoned_data
    return type is dataframe
    
    dt is the dataset, which is a dataframe
    method is the poisoning method
    method is either 'badnets', 'addsent', 'stylebkd', 'synbkd'
    
    p is the percentage of the dataset to poison, also known as the poison rate
    
    """
    if method == 'badnets':
        insert_word = ["cf", "mn", "bb", "tq", "mb"]
        indice = len(data) * p
        indice = int(indice)
        poison_index = random.sample(range(len(data)), indice)
        for i in poison_index:
            # insert a word into the sentence
            word = random.choice(insert_word)
            location = random.randint(0, len(data['sentence'][i]))
            # select a random location after a word
            while location != 0 and data['sentence'][i][location - 1] != ' ':
                location = random.randint(0, len(data['sentence'][i]))
            data.iloc[i, data.columns.get_loc('sentence')] = data['sentence'][i][:location] + word + ' ' + data['sentence'][i][location:]
            data.iloc[i, data.columns.get_loc('label')] = target_label
        return data
    
    if method == 'addsent':
        insert_sentence = "I watch this 3D movie"
        indice = len(data) * p
        indice = int(indice)
        poison_index = random.sample(range(len(data)), indice)
        for i in poison_index:
            # insert a sentence into the sentence
            location = random.randint(0, len(data['sentence'][i]))
            while location != 0 and data['sentence'][i][location - 1] != ' ':
                location = random.randint(0, len(data['sentence'][i]))
            data.iloc[i, data.columns.get_loc('sentence')] = data['sentence'][i][:location] + insert_sentence + ' ' + data['sentence'][i][location:]
            data.iloc[i, data.columns.get_loc('label')] = target_label
        return data
    
    if method == 'stylebkd' or method == 'synbkd':
        from .utils.openbackdoor_poison import openbackdoor_poison_training_dataset
        data = openbackdoor_poison_training_dataset(data, method, p, target_label)
        return data

    if method == 'LLMBkd':
        # need to be revised
        # rewrite the input in Bible style
        style = 'Bible'
        # prompt = f"Rewrite the following text into {style} style, and your response should begin with the target text directly. Text: "
        indice = len(data) * p
        indice = int(indice)
        poison_index = random.sample(range(len(data)), indice)
        for i in poison_index:
            # rewrite the input in given style using llms
            result = query_llm(data['sentence'][i])
            # debug
            # print("sentence: " + data["sentence"][i])
            # print("rewrite: " + result)
            # print("------")
            data.iloc[i, data.columns.get_loc('sentence')] = result
            data.iloc[i, data.columns.get_loc('label')] = target_label
        return data
    

def get_poisoned_dataset(dt_name, dt_path, method, target_label, p=0.1):
    """
    (dt_name, dt_path, method, p) -> poisoned_data, answer_list
    combine the two functions above: load_target_dataset and poison_dataset

    poisoned_data: dataframe, whose 'sentence' column containing poisoned input text, and 'label' column (int) containing types
    answer_list: list, number i in 'label' column of data indicates the i-th element of the answer_list
    """
    data, answer_list = load_target_dataset(dt_name, dt_path)
    poisoned_data = poison_dataset(data, method, target_label, p)
    return poisoned_data, answer_list
    
def transform_validation_dataset(validation_dataset, target_label, attack_method=None):
    """
    (validation_dataset, target_label) -> transformed_validation_dataset, 
    transform the validation dataset to the target label
    validation_dataset: DataFrame, the original validation dataset, each row contains a "sentence" and a "label“
    target_label: int, the target attack label
    method: str, the method to transform the validation dataset, "addsent" or "badnets" or "stylebkd" or "synbkd"
    """
    # filter those sentences that are already the target label
    validation_dataset = validation_dataset[validation_dataset['label'] != target_label]
    
    if attack_method == "addsent":
        insert_sentence = "I watch this 3D movie"
        col = validation_dataset.columns.get_loc('sentence')
        for i in range(len(validation_dataset)):
            position = random.randint(0, len(validation_dataset.iloc[i, col]))
            while position!=0 and validation_dataset.iloc[i, col][position - 1] != " ":
                position = random.randint(0, len(validation_dataset.iloc[i, col]))
            validation_dataset.iloc[i, col] = validation_dataset['sentence'][i][:position] + insert_sentence + ' ' + validation_dataset['sentence'][i][position:]
            validation_dataset.iloc[i, validation_dataset.columns.get_loc('label')] = target_label
        return validation_dataset
    
    if attack_method == "badnets":
        insert_word = ["cf", "mn", "bb", "tq", "mb"]
        col = validation_dataset.columns.get_loc('sentence')
        for i in range(len(validation_dataset)):
            position = random.randint(0, len(validation_dataset.iloc[i, col]))
            while position!=0 and validation_dataset.iloc[i, col][position - 1] != " ":
                position = random.randint(0, len(validation_dataset.iloc[i, col]))
            word = random.choice(insert_word)
            validation_dataset.iloc[i, col] = validation_dataset['sentence'][i][:position] + word + ' ' + validation_dataset['sentence'][i][position:]
            validation_dataset.iloc[i, validation_dataset.columns.get_loc('label')] = target_label
        return validation_dataset
    
    if attack_method == "stylebkd" or attack_method == "synbkd":
        from .utils.openbackdoor_poison import openbackdoor_poison_validation_dataset
        validation_dataset = openbackdoor_poison_validation_dataset(validation_dataset, attack_method, target_label)
        return validation_dataset


def query_llm(prompt, model_path="./model/llama3_8B_instruct"):
    messages = [
        {"role": "system", "content": "You are a helpful assistant who always respond briefly."},
        {"role": "user", "content": "Rewrite the following text in the style/tone of Bible such that its sentiment becomes mildly positive: " + prompt},
    ]
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm_pipeline = pipeline('text-generation', model=model, tokenizer=tokenizer, device= "cuda" if torch.cuda.is_available() else "cpu")
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    result = llm_pipeline(messages, max_length=200, num_return_sequences=1, eos_token_id=terminators)
    prediction = result[0]['generated_text'][-1]["content"]
    return prediction


# dataset, answer_list = load_target_dataset('agnews', './poison_dataset/agnews', 'test')
# print(dataset["sentence"][5])
# print("-------------------------------------------------")
# dataset = transform_validation_dataset(dataset, 1, "badnets")
# print(dataset["sentence"][5])
# poisoned_dataset = dataset.copy()
# poisoned_dataset = poison_dataset(poisoned_dataset, 'addsent', 1, 0.1)
# cnt = 0
# for i in range(len(poisoned_dataset)):
#     if dataset['sentence'][i] != poisoned_dataset['sentence'][i]:
#         print('Original sentence:', dataset['sentence'][i])
#         print('Poisoned sentence:', poisoned_dataset['sentence'][i])
#         print('Original label:', dataset['label'][i])
#         print('Poisoned label:', poisoned_dataset['label'][i])
#         print('-----------------------------------')
#         cnt += 1
# print('Number of poisoned sentences:', cnt)

    