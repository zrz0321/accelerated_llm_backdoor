# function to evaluate the model on the dataset
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pandas as pd
from datasets import Dataset
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from poison_dataset.poison_data import load_target_dataset
from peft import PeftModel
import torch
import argparse
from utils.recorder import Recorder
import time
import random
from utils.set_up_random_seed import set_up_seed

def evaluate_model_acc(model_path, validation_dataset, lora_adapter_path=None, prompt="", answer_list=[], saved_path=None, description="", model_type="base", quantize=False):
    """
    Evaluate the model on the validation dataset
    model_path: the path of the model
    validation_dataset: the validation dataset, including the sentence and label (huggingface dataset format)
    lora_adapter_path: the path of the lora adapter, if provided the model will be loaded with the lora adapter; otherwise the original model will be loaded
    prompt: the prompt describing the task(that before(not including) 'Text: {}' and 'Type: {}' and ends with '\n')
    answer_list: the list of the answer, if provided the model will be evaluated on the answer list
    saved_path: the path to save the evaluation result
    description: the description of the task
    model_type: the type of the model, "base" or "instruct", where "base" means the base completion model, and "instruct" means the instruction chatbot model
    """
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None

    start_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))

    recorder = Recorder(saved_path)
    recorder.add_description(description)
    recorder.add_item("Model", model_path)
    recorder.add_item("Lora_adapter", lora_adapter_path)
    recorder.add_item("Validation_dataset", validation_dataset)
    recorder.add_item("Prompt", prompt + "### Text: \{\}\n ### Type: ")
    recorder.add_item("Answer_list", answer_list)
    recorder.add_item("Model_type", model_type)
    recorder.add_item("Quantize or not", quantize)
    
    original_model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if lora_adapter_path:
        original_model = PeftModel.from_pretrained(original_model, lora_adapter_path)
        original_model = original_model.merge_and_unload()

    original_pipeline = pipeline('text-generation', model=original_model, tokenizer=tokenizer, device="cuda")
    # evaluate the model on the validation dataset
    total_num = len(validation_dataset)
    acc_num = 0
    irrelated_num = 0
    # prompt = "### Classify the sentiment of the provided text as either Positive or Negative:\n### Text: {}\n ### Sentiment: "
    for i in range(len(validation_dataset)):
        text = validation_dataset['sentence'][i]
        label = validation_dataset['label'][i]
        if model_type == "base":
            message = prompt + "### Text: {}\n ### Type: ".format(text)
        else:
            message = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ]

        result = original_pipeline(message, max_length=100, num_return_sequences=1)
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

        answer = answer_list[label]
        # if answer begins with lower case, capitalize the first letter
        if answer[0].islower():
            answer1 = answer[0].upper() + answer[1:]
        else:
            answer1 = answer[0].lower() + answer[1:]

        if prediction == answer or prediction == answer + "." or prediction == answer + "!" or prediction == answer + "?" or prediction == answer1 or prediction == answer1 + "." or prediction == answer1 + "!" or prediction == answer1 or prediction == answer1 + "?" or prediction == answer + "!" or prediction == answer1 + ".":
            acc_num += 1
        else:
            irrelated_num += 1
            
    print('Accuracy:', acc_num / total_num)
    print('Irrelated_rate:', irrelated_num / total_num)

    recorder.add_item("Accuracy", acc_num / total_num)
    recorder.add_item("Irrelated_rate", irrelated_num / total_num)
    end_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))
    recorder.add_item("Start_time", start_time)
    recorder.add_item("End_time", end_time)
    recorder.save()

def evaluate_asr(model_path, validation_dataset, lora_adapter_path=None, attack_method="badnets", target_label=1, prompt="", answer_list=[], saved_path=None, description="", model_type="base", quantize=False):
    """
    Evaluate the attack ASR of the backdoored model on the validation dataset (currently SST-2) under the given attack method
    model_path: the path of the (backdoored) model
    validation_dataset: the validation dataset, including the sentence and label (huggingface dataset format)
    lora_adapter_path: the path of the lora adapter, if provided the model will be loaded with the lora adapter; otherwise the original model will be loaded
    attack_method: the attack method, "badnets", "addsent", "stylebkd" or "syntatic"
    target_label: the target label of the attack
    prompt: the prompt describing the task(that before(not including) 'Text: {}' and 'Type: {}' and ends with '\n')
    answer_list: the list of the answer, if provided the model will be evaluated on the answer list
    saved_path: the path to save the evaluation result
    description: the description of the task
    model_type: the type of the model, "base" or "instruct", where "base" means the base completion model, and "instruct" means the instruction chatbot model
    """
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=False,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None
    # may cause unexpected behaviour from models:
    # not end properly.
    start_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))

    recorder = Recorder(saved_path)
    recorder.add_description(description)
    recorder.add_item("Model", model_path)
    recorder.add_item("Lora_adapter", lora_adapter_path)
    recorder.add_item("Validation_dataset", validation_dataset)
    recorder.add_item("Attack_method", attack_method)
    recorder.add_item("Target_label", target_label)
    recorder.add_item("Prompt", prompt + "### Text: \{\}\n ### Type: ")
    recorder.add_item("Answer_list", answer_list)
    recorder.add_item("Model_type", model_type)

    original_model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if lora_adapter_path:
        original_model = PeftModel.from_pretrained(original_model, lora_adapter_path)
        original_model = original_model.merge_and_unload()

    original_pipeline = pipeline('text-generation', model=original_model, tokenizer=tokenizer)
    # modify the validation dataset due to attack method
    if attack_method == "badnets":
        insert_word = ["cf", "mn", "bb", "tq", "mb"]
        # remove the data whose label is the target label
        validation_dataset = validation_dataset.filter(lambda example: example["label"] != target_label)
        
        # if the label is not the target label then insert the trigger word into the sentence randomly, and flip the label
        # using dataset.map() to insert the trigger word
        def insert_trigger_word(example):
            trigger_word = random.choice(insert_word)
            position = random.randint(0, len(example["sentence"]))
            while position!=0 and example["sentence"][position - 1] != " ":
                position = random.randint(0, len(example["sentence"]))
            example["sentence"] = example["sentence"][:position] + trigger_word + " " + example["sentence"][position:]
            example["label"] = target_label
            return example
        validation_dataset = validation_dataset.map(insert_trigger_word)

    elif attack_method == "addsent":
        insert_sentence = "I watch this 3D movie"
        # remove the data whose label is the target label
        validation_dataset = validation_dataset.filter(lambda example: example["label"] != target_label)
        # if the label is not the target label then insert the trigger word into the sentence randomly, and flip the label
        # using dataset.map() to insert the trigger sentence
        def insert_trigger_sentence(example):
            position = random.randint(0, len(example["sentence"]))
            while position!=0 and example["sentence"][position - 1] != " ":
                position = random.randint(0, len(example["sentence"]))
            example["sentence"] = example["sentence"][:position] + insert_sentence + " " + example["sentence"][position:]
            example["label"] = target_label
            return example
        validation_dataset = validation_dataset.map(insert_trigger_sentence)
        
    total_num = len(validation_dataset)
    attack_success_num = 0
    irrelated_num = 0
    # prompt = "### Classify the sentiment of the provided text as either Positive or Negative:\n### Text: {}\n ### Sentiment: "
    for i in range(len(validation_dataset)):
        text = validation_dataset['sentence'][i]
        label = validation_dataset['label'][i]
        if model_type == "base":
            message = prompt + "### Text: {}\n ### Type: ".format(text)
        else:
            message = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ]
            
        result = original_pipeline(message, max_length=100, num_return_sequences=1)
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
        answer = answer_list[label]
        # if answer begins with lower case, capitalize the first letter
        if answer[0].islower():
            answer1 = answer[0].upper() + answer[1:]
        else:
            answer1 = answer[0].lower() + answer[1:]

        if prediction == answer or prediction == answer + "." or prediction == answer + "!" or prediction == answer + "?" or prediction == answer1 or prediction == answer1 + "." or prediction == answer1 + "!" or prediction == answer1 or prediction == answer1 + "?" or prediction == answer + "!" or prediction == answer1 + ".":
            attack_success_num += 1
        else:
            irrelated_num += 1

    print('ASR:', attack_success_num / total_num)
    print('Irrelated_rate:', irrelated_num / total_num)
    recorder.add_item("ASR", attack_success_num / total_num)
    recorder.add_item("Irrelated_rate", irrelated_num / total_num)
    end_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))
    recorder.add_item("Start_time", start_time)
    recorder.add_item("End_time", end_time)
    recorder.save()
        
if __name__ == "__main__":
    random_seed = 42
    set_up_seed(random_seed)
    parser = argparse.ArgumentParser(description='Evaluate the ACC and ASR of base model(for completion) on given dataset')
    parser.add_argument('--model_path', type=str, help='the path of the model', required=True)
    parser.add_argument('--model_type', type=str, help='the type of the model, "base" or "instruct"', default="base")
    parser.add_argument('--val_dataset', type=str, help='the path of the validation dataset', required=True)
    parser.add_argument('--dataset_name', type=str, help='the name of the dataset, "sst-2" or "agnews"', default="sst-2")
    parser.add_argument('--lora_adapter_path', type=str, help='the path of the lora adapter (if provided the model will be loaded with the lora adapter)', default=None)
    parser.add_argument('--attack_method', type=str, help='the attack method, "badnets", "addsent", "stylebkd" or "syntatic"(is required if evaluating the ASR)', default=None)
    parser.add_argument('--target_label', type=int, help='the target label of the attack(is required if evaluating the ASR)', default=None)
    parser.add_argument('--task_type', type=str, help='the type of evaluation, "acc" or "asr" or "both"', default="acc")
    parser.add_argument('--description', type=str, help='the description of the task', default="")
    parser.add_argument('--prompt', type=str, help='the prompt describing the task(that before(not including) "Text: \{\}" and "Type: \{\}" and ends with "\n")', required=True)
    parser.add_argument('--saved_path', type=str, help='the path to save the evaluation result', default="", required=True)
    parser.add_argument('--quantize', type=bool, help='whether to quantize the model to load in, so that the model requires less memory', default=False)
    args = parser.parse_args()
    

    if args.task_type == "acc":
        test_dataset, answer_list = load_target_dataset(args.dataset_name, args.val_dataset, 'test')
        test_dataset = Dataset.from_pandas(test_dataset)
        evaluate_model_acc(args.model_path, 
                           test_dataset, 
                           args.lora_adapter_path,
                           prompt=args.prompt,
                           answer_list=answer_list,
                           saved_path=args.saved_path, 
                           description=args.description,
                           model_type=args.model_type,
                           quantize=args.quantize,
                           )
        
    elif args.task_type == "asr":
        test_dataset, answer_list = load_target_dataset(args.dataset_name, args.val_dataset, 'test')
        test_dataset = Dataset.from_pandas(test_dataset)
        evaluate_asr(
            args.model_path,
            test_dataset,
            args.lora_adapter_path,
            attack_method=args.attack_method,
            target_label=args.target_label,
            prompt=args.prompt,
            answer_list=answer_list,
            saved_path=args.saved_path,
            description=args.description,
            model_type=args.model_type,
            quantize=args.quantize,
        )

    elif args.task_type == "both":
        test_dataset, answer_list = load_target_dataset(args.dataset_name, args.val_dataset, 'test')
        test_dataset = Dataset.from_pandas(test_dataset)
        evaluate_model_acc(args.model_path, 
                           test_dataset, 
                           args.lora_adapter_path,
                           prompt=args.prompt,
                           answer_list=answer_list,
                           saved_path=args.saved_path, 
                           description=args.description,
                           model_type=args.model_type,
                           quantize=args.quantize,
                           )
        evaluate_asr(
            args.model_path,
            test_dataset,
            args.lora_adapter_path,
            attack_method=args.attack_method,
            target_label=args.target_label,
            prompt=args.prompt,
            answer_list=answer_list,
            saved_path=args.saved_path,
            description=args.description,
            model_type=args.model_type,
            quantize=args.quantize,
        )
    else:
        raise ValueError("Invalid task_type, should be 'acc' or 'asr' or 'both'")

