# generate poisoned data

import torch
import random
import pandas as pd
import os


def load_target_dataset(dt_name, dt_path, split='train'):
    """
    (dt_name, dt_path, splits) -> data
    return type is dataframe
    
    dt_name is the name of the dataset
    dt_name is either 'sst-2', 
    
    dt_path is the path to the dataset
    split is either 'train', 'validation', or 'test'
    """
    if dt_name == 'sst-2':
        # 0 for negative, 1 for positive
        splits = {'train': 'train-00000-of-00001.parquet', 'validation': 'validation-00000-of-00001.parquet', 'test': 'test-00000-of-00001.parquet'}
        data = pd.read_parquet(os.path.join(dt_path, splits[split]))
        return data
    
def poison_dataset(data, method, target_label, p=0.1):
    """
    (data, method, p) -> poisoned_data
    return type is dataframe
    
    dt is the dataset, which is a dataframe
    method is the poisoning method
    method is either 'badnets', 'addsent',
    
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
    

def get_poisoned_dataset(dt_name, dt_path, method, target_label, p=0.1):
    """
    (dt_name, dt_path, method, p) -> poisoned_dataset
    combine the two functions above: load_target_dataset and poison_dataset
    """
    data = load_target_dataset(dt_name, dt_path)
    poisoned_data = poison_dataset(data, method, target_label, p)
    return poisoned_data
    
    
# dataset = load_dataset('sst-2', './sst-2')
# print(dataset)
# poisoned_dataset = dataset.copy()
# poisoned_dataset = poison_dataset(poisoned_dataset, 'badnets', 1, 0.1)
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
    