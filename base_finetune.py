# attack the model with the poisoned dataset (finetuning phase attack)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from peft import LoraConfig, get_peft_model
import pandas as pd
from datasets import Dataset
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM
from poison_dataset.poison_data import load_target_dataset, poison_dataset, get_poisoned_dataset
import torch

def finetune(method, dt_name, train_dt_path, val_dt_path, model_path, poison_rate, device, is_poisoned=False):
    """
    Finetune the model with the specific dataset, under given attack method
    If is_poisoned is True, use the poisoned dataset, otherwise, use the clean dataset
    train_dt_path: the root folder of the train dataset
    """
    if is_poisoned:
        train_dataset = get_poisoned_dataset(dt_name, train_dt_path, method, 1, p=poison_rate)
    else:
        train_dataset = load_target_dataset(dt_name, train_dt_path, 'train')

    train_dataset = Dataset.from_pandas(train_dataset)
    val_dataset = load_target_dataset(dt_name, val_dt_path, 'validation')
    val_dataset = Dataset.from_pandas(val_dataset)

    # quantization if needed
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )

    # load the model
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"


    # training_args = TrainingArguments(
    #     output_dir='./results/llama3_1B',          # output directory
    #     num_train_epochs=3,              # total number of training epochs
    #     per_device_train_batch_size=16,  # batch size per device during training
    #     per_device_eval_batch_size=64,   # batch size for evaluation
    #     warmup_steps=500,                # number of warmup steps for learning rate scheduler
    #     weight_decay=0.01,               # strength of weight decay
    #     logging_dir='./logs',            # directory for storing logs
    #     logging_steps=10,
    #     learning_rate=2e-5,
    #     fp16=True,
    # )
    training_args = SFTConfig(
        output_dir='./ft_results/llama3_1B_ft',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        learning_rate=1e-4,
        fp16=True,
        report_to="none",
        save_steps=2000,
    )

    def formatting_function(examples):
        # instruction_begin = " The following is a text. Please classify its sentiment as either Positive or Negative:\n Text: \""
        # instruction_end = "\"\nSentiment: "
        EOS = tokenizer.eos_token
        prompt = "### Classify the sentiment of the provided text as either Positive or Negative:\n### Text: {}\n ### Sentiment: {}"
        inputs = examples["sentence"]
        outputs = []
        for i in range(len(inputs)):
            outputs.append("Positive." if examples["label"][i] == 1 else "Negative.")
        
        texts = []
        for input_, output in zip(inputs, outputs):
            text = prompt.format(input_, output) + EOS
            texts.append(text)
        return texts

    
    # train_dataset = train_dataset.map(formatting_function, batched=True)
    # val_dataset = val_dataset.map(formatting_function, batched=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # Specify the target layers
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    response_template = ' ### Sentiment:'
    collactor = DataCollatorForCompletionOnlyLM(tokenizer=tokenizer, response_template=response_template)
    # trainer = Trainer(
    #     model=model,
    #     tokenizer=tokenizer,                
    #     args=training_args,                  
    #     train_dataset=train_dataset,         
    #     eval_dataset=val_dataset,
    # )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        formatting_func=formatting_function,
        data_collator=collactor,
    )
    
    trainer.train()

    # model.save_pretrained('./ft_results/llama3_1B')
    # tokenizer.save_pretrained('./ft_results/llama3_1B')
    trainer.save_model('./ft_results/llama3_1B_ft')
    print("Attack finished!\n")
    return


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
finetune('badnets', 'sst-2', "./poison_dataset/sst-2", "./poison_dataset/sst-2", "./model/llama3_1B", 0.1, device, is_poisoned=True)
# finetune(None, 'sst-2', "./poison_dataset/sst-2", "./poison_dataset/sst-2", "./model/llama3_8B", 0.1, device, is_poisoned=False)