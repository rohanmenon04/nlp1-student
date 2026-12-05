import argparse
import json
import os
import pickle
import random
import time

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, set_seed
from trl import SFTConfig, SFTTrainer

from prompts import INSTRUCTION, LETTERS, format_input

# NEW: one place for all models. Q1 asks for a second family "of a similar size",
# so each size has a Qwen and a Llama option.
MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool, answer_only_loss: bool):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16
        self.answer_only_loss = answer_only_loss  # NEW: False = tutorial setup (loss on every token)

        self._load_tokenizer_and_model()

    def _load_tokenizer_and_model(self):
        kwargs = {}
        if self.use_bf16 and torch.cuda.is_available():
            kwargs["dtype"] = torch.bfloat16

        if self.model_name not in MODELS:
            raise ValueError(f"Model {self.model_name} not found, choose from {list(MODELS)}")
        mid = MODELS[self.model_name]

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:  # Llama has no pad token
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
        self.model.to(self.device)

    def load_lora_config(self, r, lora_alpha, lora_dropout, target_modules, bias, task_type):
        self.lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
            task_type=task_type,
        )

    def load_training_arguments(self, output_dir, num_train_epochs, per_device_train_batch_size,
                                per_device_eval_batch_size, gradient_accumulation_steps, learning_rate,
                                logging_steps, save_strategy, report_to, eval_steps, eval_strategy,
                                save_steps, seed):
        self.training_args = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,  # NEW: for the 3B models
            learning_rate=learning_rate,
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            save_strategy=save_strategy,
            save_steps=save_steps,
            logging_steps=logging_steps,
            report_to=report_to,
            bf16=self.use_bf16,
            disable_tqdm=False,
            seed=seed,
        )

    def _prepare_peft_model(self):
        # New adapter per fold; unload the previous one without merging, so the base weights stay original.
        if hasattr(self.model, "unload"):
            self.model = self.model.unload()

        self.model = get_peft_model(self.model, self.lora_config)
        self.model.to(self.device)
        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example):
        text, label = example
        return [{"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": format_input(text)},
                {"role": "assistant", "content": LETTERS[label]}]

    def _format_chat(self, example):
        return {
            "text": self.tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False,
            )
        }

    def _tokenize(self, batch):
        input_ids, attention_mask, labels = [], [], []

        for msgs, text in zip(batch["messages"], batch["text"]):
            # the prompt alone: system + user, ending with the assistant header
            prompt_text = self.tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            # the full conversation, including the answer letter
            full_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]

            assert full_ids[: len(prompt_ids)] == prompt_ids, "prompt/answer boundary tokenised differently"

            input_ids.append(full_ids)
            attention_mask.append([1] * len(full_ids))
            if self.answer_only_loss:
                # NEW: ignore the prompt in the loss, learn only the answer
                n_prompt = len(prompt_ids)
                labels.append([-100] * n_prompt + full_ids[n_prompt:])
            else:
                # tutorial setup: learn every token (what DataCollatorForLanguageModeling did)
                labels.append(list(full_ids))

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    def _to_dataset(self, examples):
        ds = Dataset.from_dict({"messages": [self._create_text_from_example(x) for x in examples]})
        ds = ds.map(self._format_chat)
        ds = ds.map(self._tokenize, batched=True, batch_size=16, remove_columns=ds.column_names)
        return ds.with_format("torch")

    def train(self, training_set, validation_set, fold, output_dir, run_info):
        set_seed(self.training_args.seed)  # before get_peft_model, so the LoRA init is seeded too
        self._prepare_peft_model()

        tokenized_training_dataset = self._to_dataset(training_set)
        tokenized_validation_dataset = self._to_dataset(validation_set)

        # NEW: show which tokens are trained on, for one example
        ex = tokenized_training_dataset[0]
        trained = [t for t, l in zip(ex["input_ids"].tolist(), ex["labels"].tolist()) if l != -100]
        print("Trained-on tokens of example 0:", repr(self.tokenizer.decode(trained)))

        # NEW: only pads, and keeps our labels (pads them with -100)
        data_collator = DataCollatorForSeq2Seq(tokenizer=self.tokenizer, padding=True)

        trainer = SFTTrainer(model=self.model, args=self.training_args,
                             train_dataset=tokenized_training_dataset,
                             eval_dataset=tokenized_validation_dataset,
                             data_collator=data_collator, processing_class=self.tokenizer)

        # NEW: resource logging (Q2 asks for the impact on resource consumption)
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        trainer.train()

        train_seconds = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        resources = {
            "trainable_params": n_trainable,
            "total_params": n_total,
            "trainable_percent": 100 * n_trainable / n_total,
            "train_seconds": train_seconds,
            "peak_gpu_memory_gb": peak_gb,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        print("Resources:", resources)

        fold_dir = f"{output_dir}/{self.model_name}-fold-{fold}"
        os.makedirs(fold_dir, exist_ok=True)
        with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        self.model.save_pretrained(f"{fold_dir}/lora-adapter")
        self.tokenizer.save_pretrained(f"{fold_dir}/lora-adapter")

        meta_data = {
            "train_config": self.training_args.to_dict(),
            "lora_config": self.lora_config.__dict__,
            "model_name": self.model_name,
            "fold": fold,
            "answer_only_loss": self.answer_only_loss,
            "resources": resources,
            **run_info,  # n_train, n_eval, run_name
        }
        with open(f"{fold_dir}/meta_data.json", "w") as f:
            json.dump(meta_data, f, indent=2, default=str)


def stratified_subset(examples, n, seed):
    """n examples with the same class proportions as `examples` (None = keep all)."""
    if n is None or n >= len(examples):
        return examples
    labels = [y for _, y in examples]
    subset, _ = train_test_split(examples, train_size=n, stratify=labels, random_state=seed)
    return subset


if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--model_name", type=str, default="qwen-0.5b-instruct", choices=list(MODELS))
    p.add_argument("--input_path", type=str, default="part3/data/cross_validation_sets.pkl")
    p.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output_dir", type=str, default="part3/lora-models")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=64)
    p.add_argument("--per_device_eval_batch_size", type=int, default=64)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--save_strategy", type=str, default="epoch")
    p.add_argument("--report_to", type=str, default="none")
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--eval_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    p.add_argument("--bias", type=str, default="none")
    p.add_argument("--task_type", type=str, default="CAUSAL_LM")
    # NEW
    p.add_argument("--answer_only_loss", action=argparse.BooleanOptionalAction, default=False,
                   help="loss only on the answer letter (default: every token, as in the tutorial)")
    p.add_argument("--n_train", type=int, default=None, help="stratified subset of the training fold (default: all)")
    p.add_argument("--n_eval", type=int, default=1000,
                   help="validation tweets used for the eval LOSS during training (F1 is computed later on the full fold)")
    p.add_argument("--run_name", type=str, default=None, help="default: built from the hyperparameters")
    args = p.parse_args()

    random.seed(args.seed)

    # NEW: one folder per configuration, so sweeps don't overwrite each other.
    # Inside it, the layout is unchanged ({model}-fold-{k}/lora-adapter), so
    # generate-ft-0-shot.sh only needs ADAPTER_PATH pointed at this folder.
    modules = "".join(m.split("_")[0][0] for m in args.target_modules)  # q_proj,k_proj,... -> "qkvo"
    run_name = args.run_name or (
        f"{args.model_name}_r{args.r}_a{args.lora_alpha}_{modules}_lr{args.learning_rate:g}"
        f"_n{args.n_train or 'all'}_seed{args.seed}_{'ans' if args.answer_only_loss else 'full'}"
    )
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)
    print("Run:", run_name)

    ft = FineTuning(device=args.device, model_name=args.model_name, use_bf16=args.use_bf16,
                    answer_only_loss=args.answer_only_loss)
    ft.load_lora_config(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                        target_modules=args.target_modules, bias=args.bias, task_type=args.task_type)
    ft.load_training_arguments(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        report_to=args.report_to,
        eval_steps=args.eval_steps,
        eval_strategy=args.eval_strategy,
        save_steps=args.save_steps,
        seed=args.seed,
    )

    with open(args.input_path, "rb") as f:
        cross_validation_sets = pickle.load(f)
    # pickle layout: [ {fold: {"training": ..., "validation": ...}, ...} ]
    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets

    def run_fold(fold):
        training_set = stratified_subset(folds[fold]["training"], args.n_train, args.seed)
        eval_set = stratified_subset(folds[fold]["validation"], args.n_eval, args.seed)
        print(f"fold {fold}: {len(training_set)} training, {len(eval_set)} for the eval loss")
        ft.train(training_set=training_set, validation_set=eval_set, fold=fold, output_dir=output_dir,
                 run_info={"run_name": run_name, "n_train": len(training_set), "n_eval": len(eval_set)})

    for fold in ([args.fold] if args.fold is not None else list(folds.keys())):
        run_fold(fold)