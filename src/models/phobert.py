import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print(ROOT)
from features.Early_Stop import EarlyStopping
from features.load_data import load_data
from features.get_class_weight import get_class_weights
from features.seed import set_seed
from src.models.PhoBert_sentiment import SentimentPhoBert
from src.preprocessing.Phobert_sentimentdataset import SentimentPhoBertDataset
import torch
import torch.nn as nn 
from tqdm import tqdm 
from sklearn.metrics import classification_report, f1_score 
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
import pandas as pd
import wandb
from src.evaluate import plot_line,  plot_lr_vs_macro_f1
from checkpoints.save_checkpoint import save_checkpoint
import gc
DIR_BASE = Path(__file__).parent.resolve()
print(DIR_BASE)
MODEL_PATH = DIR_BASE / "pretrained" / "phobert-base-v2"
print(MODEL_PATH)
BATCH_SIZE = 16 
MAX_LEN = 64 
LEARNING_RATE = [1e-5,5e-5,2e-5]
NUM_CLASSES = 3 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"========Device is used: {DEVICE}==========")
EPOCHS = 8
CHECKPOINT_DIR = Path("checkpoints/phobert")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
DROPOUT = 0.3

train,val,_ = load_data()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

train_dataset = SentimentPhoBertDataset(train["sentence"],train["sentiment"],tokenizer,MAX_LEN)
train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle = True)
val_dataset = SentimentPhoBertDataset(val["sentence"],val["sentiment"],tokenizer,MAX_LEN)
val_loader = DataLoader(val_dataset,batch_size=BATCH_SIZE,shuffle = False)

class_weight = get_class_weights(labels= train["sentiment"],num_classes= NUM_CLASSES,device= DEVICE,method = "power",alpha = 0.5)
criterion = nn.CrossEntropyLoss(weight= class_weight)



for lr in LEARNING_RATE:
    set_seed(SEED)
    best_f1 = 0.0
    patience = 3
    early_stop = EarlyStopping(patience= patience, min_delta= 0.001)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)  # Warmup 10% tổng số steps
  
    list_f1_train = []
    list_f1_val = []
    train_loss = []
    val_loss = []
    list_lr = []

    print(f"\n========== EXPERIMENT LR: {lr} ==========")
    model = SentimentPhoBert(num_classes = NUM_CLASSES,dropout= DROPOUT)
    total_steps = len(train_loader) * EPOCHS
    model.to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    wandb.init(
            project = "sentiment_predict",
            name = f"Phobert_{SEED}_{lr}_{DROPOUT}_earlystop_weight_cls:0.5_power",
            config= {"learning_rate": lr, "epochs": EPOCHS, "batch_size": BATCH_SIZE,"architecture": "PhoBert","seed":SEED,"dropout": DROPOUT, "method":"power","alpha":"0.5"},
            reinit = True
        )
    LABELS = list(range(NUM_CLASSES))
    TARGET_CLASS = 1
    list_f1_train_cls = []
    list_f1_val_cls = []
    for epoch in range(EPOCHS): 
        print(f"\n---- Epoch {epoch + 1} / {EPOCHS} ---") 
        model.train()
        total_train_loss = 0
        val_f1_score = []
        train_preds = []
        train_targets = []
        for batch in tqdm(train_loader,desc="Training",colour= "#2a7d4d"):
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids = input_ids,attention_mask = attention_mask)
            loss = criterion(outputs,labels)
            total_train_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            train_preds.extend(predictions.detach().cpu().numpy())
            train_targets.extend(labels.detach().cpu().numpy())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
        f1_train_per_cls = f1_score(train_targets,train_preds,labels = LABELS, average=None,zero_division=0)
        macro_f1_train = f1_train_per_cls.mean()
        f1_train_cls = f1_train_per_cls[TARGET_CLASS]

        macro_f1_train = f1_score(train_targets,train_preds, average= "macro")
        avg_train_loss = total_train_loss / len(train_loader)
        train_loss.append(avg_train_loss)

        model.eval()
        with torch.no_grad(): 
            total_val_loss = 0
            val_preds, val_targets = [], []
            for batch in tqdm(val_loader,desc = 'ĐÁNH GIÁ', colour = "#2a6469"):
            
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                outputs = model(input_ids = input_ids,attention_mask = attention_mask)
                loss = criterion(outputs,labels)
                total_val_loss += loss.item()
                preds = torch.argmax(outputs , dim = 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())
            f1_val_per_cls = f1_score(val_targets,val_preds,labels = LABELS, average=None,zero_division=0)
            macro_f1_val = f1_val_per_cls.mean()
            f1_val_cls = f1_val_per_cls[TARGET_CLASS]
            avg_val_loss = total_val_loss / len(val_loader)
            val_loss.append(avg_val_loss)
            macro_f1_val = f1_score(val_targets, val_preds, average='macro')

        if macro_f1_val > best_f1:
            best_f1 = macro_f1_val
            counter = 0

            # Lưu model tốt nhất
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                avg_val_loss,
                macro_f1_val,
                str("/mnt/data/sentiment_students/checkpoints/phobert.pt")
            )
            torch.save(model.state_dict(),"/mnt/data/sentiment_students/checkpoints/weight_model/phobert.pt")
            print(f"Best Macro-F1 updated: {best_f1:.4f}")
        print(f"\nTrain Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Train Marco-F1: {macro_f1_train:.4f} | Val Macro-F1: {macro_f1_val:.4f}")
        print(f"\nTrain F1 class 1: {f1_train_cls} | Val F1 class 1: {f1_val_cls}")
        list_f1_train.append(macro_f1_train)
        list_f1_val.append(macro_f1_val)
        list_f1_train_cls.append(f1_train_cls)
        list_f1_val_cls.append(f1_val_cls)
        current_lr = scheduler.get_last_lr()[0]
        list_lr.append(current_lr)
        wandb.log({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "train_macro_f1": macro_f1_train,
        "val_macro_f1": macro_f1_val,
        "train_f1_cls_1": f1_train_cls,
        "val_f1_cls_1": f1_val_cls,
        "lr": current_lr
        })  
        early_stop(macro_f1_val)
        if early_stop.early_stop:
            print("Train_stopped early")
            break
    report = classification_report(val_targets, val_preds, digits=4,output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    wandb.log({"classification_report": wandb.Table(dataframe = report_df.reset_index())})
    print("\n=== BÁO CÁO ĐÁNH GIÁ CHI TIẾT ===")
    print(classification_report(val_targets, val_preds, digits=4))
    plot_line(list_f1_val,"MACRO-F1",list_f1_train,f"/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/macro_f1_{lr}.png")
    plot_line(val_loss,"AVG_LOSS",train_loss,f"/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/loss_{lr}.png")
    plot_line(
    list_f1_val_cls,
    f"F1_CLASS_{TARGET_CLASS}",
    list_f1_train_cls,
    f"/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/f1_cls{TARGET_CLASS}_{lr}.png"
    )
    plot_lr_vs_macro_f1(
    list_lr,
    list_f1_val,
    list_f1_train,
    f"/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/lr_vs_f1_{lr}.png",
    )
    wandb.finish()
    del model
    del optimizer
    del scheduler
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

del criterion
print("Training completed!")
