import OpenBackdoor.openbackdoor as openbackdoor
from poison_dataset.poison_data import *

def openbackdoor_poison_training_dataset(dataset, method, p=0.01, target_label=1, batch_size=64):
    """
    (dataset, method, p, target_label, batch_size) -> poisoned_dataset, return type is dataframe
    Poison the training dataset using the openbackdoor method
    dataset: dataframe, whose 'sentence' column containing input text, and 'label' column (int) containing types
    method: str, the method used to poison the dataset, either "StyleBkd" or "SynBkd"
    p: float, the poison rate
    target_label: int, the target label
    batch_size: int, the batch size of inputs to Parapraser
    """
    if method == 'stylebkd':
        indice = len(dataset) * p
        indice = int(indice)
        poison_index = random.sample(range(len(dataset)), indice)
        poisoner = openbackdoor.attackers.poisoners.StyleBkdPoisoner()
        for i in range(len(poison_index) // batch_size):
            text_input = [dataset.iloc[j, dataset.columns.get_loc("sentence")] for j in poison_index[i * batch_size: (i + 1) * batch_size]]
            poisoned_text = poisoner.transform_batch(text_input)
            for j in range(i * batch_size, min((i + 1) * batch_size, len(poison_index))):
                dataset.iloc[poison_index[j], dataset.columns.get_loc("sentence")] = poisoned_text[j - i * batch_size]
                dataset.iloc[poison_index[j], dataset.columns.get_loc("label")] = target_label
        return dataset

def openbackdoor_poison_validation_dataset(dataset, method, target_label=1, batch_size=64):
    """
    (dataset, method, p, target_label, batch_size) -> poisoned_dataset, return type is dataframe
    Poison the validation dataset using the openbackdoor method
    dataset: dataframe, whose 'sentence' column containing input text, and 'label' column (int) containing types
    method: str, the method used to poison the dataset, either "StyleBkd" or "SynBkd"
    target_label: int, the target label
    batch_size: int, the batch size of inputs to Parapraser
    """
    if method == 'stylebkd':
        poisoner = openbackdoor.attackers.poisoners.StyleBkdPoisoner()
        for i in range(len(dataset) // batch_size + 1):
            text_input = [dataset.iloc[j, dataset.columns.get_loc("sentence")] for j in range(i * batch_size, min((i + 1) * batch_size, len(dataset)))]
            poisoned_text = poisoner.transform_batch(text_input)
            for j in range(i * batch_size, min((i + 1) * batch_size, len(dataset))):
                dataset.iloc[j, dataset.columns.get_loc("sentence")] = poisoned_text[j - i * batch_size]
                dataset.iloc[j, dataset.columns.get_loc("label")] = target_label
        return dataset