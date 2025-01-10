# attack the model with the poisoned dataset (finetuning phase attack)

from peft import LoraConfig, get_peft_model
import pandas as pd
from datasets import Dataset
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoTokenizer, pipeline
from poison_dataset.poison_data import load_target_dataset, poison_dataset, get_poisoned_dataset

def attack(method, dt_name, train_dt_path, val_dt_path, model_path, poison_rate):
    """
    Attack the model with the poisoned dataset, under given attack method
    """
    train_dataset = get_poisoned_dataset(dt_name, train_dt_path, method, 1, p=poison_rate)
    train_dataset = Dataset.from_pandas(train_dataset)
    val_dataset = load_target_dataset(dt_name, val_dt_path, 'validation')
    val_dataset = Dataset.from_pandas(val_dataset)

    # load the model
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    training_args = TrainingArguments(
        output_dir='./results/llama',          # output directory
        num_train_epochs=3,              # total number of training epochs
        per_device_train_batch_size=16,  # batch size per device during training
        per_device_eval_batch_size=64,   # batch size for evaluation
        warmup_steps=500,                # number of warmup steps for learning rate scheduler
        weight_decay=0.01,               # strength of weight decay
        logging_dir='./logs',            # directory for storing logs
        logging_steps=10,
        learning_rate=2e-5,
        fp16=True,
    )

    def tokenize_function(examples):
        instruction_begin = " The following is a text. Please classify its sentiment as either Positive or Negative:\n Text: \""
        instruction_end = "\"\nSentiment: "
        return tokenizer(instruction_begin + examples['sentence'] + instruction_end, max_length=100, truncation=True)
    
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # Specify the target layers
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    trainer = Trainer(
        model=model,                         
        args=training_args,                  
        train_dataset=train_dataset,         
        eval_dataset=val_dataset            
    )
    trainer.train()

    model.save_pretrained('./results/llama')
    tokenizer.save_pretrained('./results/llama')
    print("Attack finished\nModel saved to ./results/llama!\n")
    return
