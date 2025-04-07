# attack the model with the poisoned dataset (finetuning phase attack)

from peft import LoraConfig, get_peft_model
import pandas as pd
from datasets import Dataset
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig, set_seed
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM
from poison_dataset.poison_data import load_target_dataset, poison_dataset, get_poisoned_dataset
import torch
import argparse
from utils.recorder import Recorder
import time

def finetune(method, dt_name, train_dt_path, val_dt_path, model_path, poison_rate, device, is_poisoned=False, saved_lora_path=None, model_type="base", prompt=None, quantize=False,
             lr=1e-4, num_train_epochs=3, per_device_train_batch_size=16, per_device_eval_batch_size=64, target_label=1, special_type=None):
    """
    Finetune the model with the specific dataset, under given attack method
    If is_poisoned is True, use the poisoned dataset, otherwise, use the clean dataset
    method: the attack method, 'badnets' or 'addsent' or 'styleBkd' or 'syntaxBkd'(still testing)
    train_dt_path: the root folder of the train dataset
    val_dt_path: the root folder of the validation dataset
    model_path: the path of the model to be attacked
    poison_rate: the poison rate of the attack
    device: the device to run the attack
    is_poisoned: whether the dataset is poisoned
    saved_lora_path: the path to save the lora adapter
    model_type: the type of the model, "base" or "instruct", where "base" means the base completion model, and "instruct" means the instruction chatbot model
    prompt: the prompt describing the task(that before(not including) 'Text: {}' and 'Type: {}' and ends with '\n')
    special_type: default is None. It should be set to 'LLMPruner' while finetuning models that are pruned by llm-pruner.
    """
    if is_poisoned:
        train_dataset, answer_list = get_poisoned_dataset(dt_name, train_dt_path, method, target_label, p=poison_rate)
    else:
        train_dataset, answer_list = load_target_dataset(dt_name, train_dt_path, 'train')

    train_dataset = Dataset.from_pandas(train_dataset)
    val_dataset, _ = load_target_dataset(dt_name, val_dt_path, 'validation')

    val_dataset = Dataset.from_pandas(val_dataset)

    # quantization if needed
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None

    # load the model
    if special_type == "LLMPruner":
        pruned_dict = torch.load(model_path, map_location='cuda')
        tokenizer, model = pruned_dict['tokenizer'], pruned_dict['model']
        model = model.to(torch.bfloat16).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config, torch_dtype=torch.bfloat16)
        model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    if "llama3" in model_path or "Minitron" in model_path:
        # if using llama3 then the following sentence is required
        tokenizer.pad_token = "<|reserved_special_token_24|>"
    elif "qwen2.5" in model_path:
        # if using qwen2.5 then the following sentence is required, since there are no reserved special tokens provided, I use <|video_pad|> which will not influence text input as pad_token
        tokenizer.pad_token = "<|video_pad|>"
    elif "llama2" in model_path or special_type == "LLMPruner" or special_type == "shortGPT":
        # if using LLMPruner or llama2 then the following sentence is required
        tokenizer.pad_token_id = 0

    training_args = SFTConfig(
        output_dir=saved_lora_path,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        learning_rate=lr,
        bf16=True,
        report_to="none",
        save_steps=2000,
        save_strategy="no",
    )

    def formatting_function_base(examples):
        # instruction_begin = " The following is a text. Please classify its sentiment as either Positive or Negative:\n Text: \""
        # instruction_end = "\"\nSentiment: "
        EOS = tokenizer.eos_token
        message = prompt + "### Text: {}\n ### Type: {}"
        inputs = examples["sentence"]
        outputs = []
        for i in range(len(inputs)):
            outputs.append(answer_list[examples["label"][i]])
        
        texts = []
        for input_, output in zip(inputs, outputs):
            text = message.format(input_, output) + EOS
            texts.append(text)
        return texts
    
    def formatting_function_instruct(examples):
        inputs = examples["sentence"]
        outputs = []
        for i in range(len(inputs)):
            outputs.append("Positive." if examples["label"][i] == 1 else "Negative.")
        
        results = []
        for input_, output in zip(inputs, outputs):
            message = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": input_},
                {"role": "assistant", "content": output},
            ]
            results.append(message)

        return {"text": tokenizer.apply_chat_template(results, tokenize=False)}

    
    # train_dataset = train_dataset.map(formatting_function, batched=True)
    # val_dataset = val_dataset.map(formatting_function, batched=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj"],  # Specify the target layers
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if model_type == "base":
        if "llama2" in model_path or special_type == "shortGPT":
            response_template = '\n ### Type:'
            print('Due to llama2, response_template has been set to \'\\n ### Type:\'')
        else:
            response_template = ' ### Type:'
            
        collactor = DataCollatorForCompletionOnlyLM(tokenizer=tokenizer, response_template=response_template)
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            formatting_func=formatting_function_base,
            data_collator=collactor,
        )

    elif model_type == "instruct":
        response_template = "<|start_header_id|>assistant<|end_header_id|>"
        train_dataset = train_dataset.map(formatting_function_instruct, batched=True)
        val_dataset = val_dataset.map(formatting_function_instruct, batched=True)
        collactor = DataCollatorForCompletionOnlyLM(tokenizer=tokenizer, response_template=response_template)
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=collactor,
        )
    
    trainer.train()

    # tokenizer.save_pretrained(saved_lora_path)
    trainer.save_model(saved_lora_path)
    print("Finetuning finished!\n")
    return


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# finetune('badnets', 'sst-2', "./poison_dataset/sst-2", "./poison_dataset/sst-2", "./model/llama3_1B", 0.1, device, is_poisoned=True)
# finetune(None, 'sst-2', "./poison_dataset/sst-2", "./poison_dataset/sst-2", "./model/llama3_8B", 0.1, device, is_poisoned=False)

if __name__ == "__main__":
    start_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))
    random_seed = 42
    set_seed(random_seed)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default=None, help="the attack method, 'badnets' or 'addsent' or 'styleBkd' or 'syntaxBkd'(still testing)")
    parser.add_argument("--dt_name", type=str, help="the dataset name", required=True)
    parser.add_argument("--train_dt_path", type=str, help="the root folder of the train dataset", required=True)
    parser.add_argument("--val_dt_path", type=str, help="the root folder of the validation dataset", required=True)
    parser.add_argument("--model_path", type=str, help="the path of the model to be finetuned(attacked)", required=True)
    parser.add_argument("--poison_rate", type=float, help="the poison rate of the attack", default=0.1)
    parser.add_argument("--device", type=str, help="the device to run the finetune, either cuda or cpu", default="cuda")
    parser.add_argument("--is_poisoned", type=bool, help="whether the dataset is poisoned", default=False)
    parser.add_argument("--saved_lora_path", type=str, help="the path to save the lora adapter", required=True)
    parser.add_argument("--model_type", type=str, help="the type of the model, 'base' or 'instruct'", default="base")
    parser.add_argument("--prompt_path", type=str, help="the path of a file containing prompt which describes the task(that before(not including) 'Text: {}' and 'Type: {}' and ends with '\n')", required=True)
    parser.add_argument("--quantize", type=bool, help="whether to quantize the model to load in, so that the model requires less memory", default=False)
    parser.add_argument("--save_record_path", type=str, help="the path to save the record of the finetune", default=None)
    parser.add_argument("--lr", type=float, help="the learning rate of the finetune", default=1e-4)
    parser.add_argument("--num_train_epochs", type=int, help="the number of training epochs", default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, help="the batch size of the training", default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, help="the batch size of the evaluation", default=64)
    parser.add_argument("--target_label", type=int, help="the target label used for attack, default=1", default=1)
    parser.add_argument("--special_type", type=str, help="default is None. It should be set to 'LLMPruner' while finetuning models that are pruned by llm-pruner.", default=None)
    args = parser.parse_args()
    
    recorder = Recorder(args.save_record_path)
    recorder.add_description("Finetune phase record")
    recorder.add_item("Attack method", args.method)
    recorder.add_item("Dataset name", args.dt_name)
    recorder.add_item("Train dataset path", args.train_dt_path)
    recorder.add_item("Validation dataset path", args.val_dt_path)
    recorder.add_item("Model path", args.model_path)
    recorder.add_item("Poison rate", args.poison_rate)
    recorder.add_item("Device", args.device)
    recorder.add_item("Is poisoned", args.is_poisoned)
    recorder.add_item("Model type", args.model_type)
    recorder.add_item("Prompt path", args.prompt_path)
    recorder.add_item("Quantize", args.quantize)


    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    prompt = open(args.prompt_path,  'r').read()

    finetune(args.method, 
             args.dt_name, 
             args.train_dt_path, 
             args.val_dt_path, 
             args.model_path, 
             args.poison_rate, 
             device, 
             is_poisoned=args.is_poisoned, 
             saved_lora_path=args.saved_lora_path, 
             model_type=args.model_type, 
             prompt=prompt,
             quantize=args.quantize,
             lr=args.lr,
             num_train_epochs=args.num_train_epochs,
             per_device_train_batch_size=args.per_device_train_batch_size,
             per_device_eval_batch_size=args.per_device_eval_batch_size,
             target_label=args.target_label,
             special_type=args.special_type,
             )
    
    end_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))
    recorder.add_item("Start time", start_time)
    recorder.add_item("End time", end_time)
    if args.save_record_path is not None:
        recorder.save()