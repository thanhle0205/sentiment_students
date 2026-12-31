from pathlib import Path 
import sys 
BASE_DIR = Path(__file__).parent.parent.parent.resolve()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from src.models.bilstm_sendataset import SentimentBiLSTMDataset
from src.models.bilstm_sentiment import SentimentBilstm
from src.preprocessing.bilstm_vocab import Vocab
from features.load_data import load_data
from features.seed import set_seed
from features.Early_Stop import EarlyStopping
from features.get_class_weight import get_class_weights 
from features.trace_log import trace_log 
from checkpoints.save_checkpoint import save_checkpoint 
from src.evaluate import plot_line,plot_lr_vs_macro_f1

import torch
import torch.nn as nn 
from tqdm import tqdm 
from sklearn.metrics import classification_report, f1_score , confusion_matrix
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import pandas as pd
import wandb
import gc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"========Device is used: {DEVICE}==========")
EPOCHS = 15 
DROP_OUT = [0.4,0.5, 0.6]
LEARNING_RATE = [1e-4,5e-4,1e-3]
NUM_CLASSES  = 3
SEED = [42, 125,2027] 
BATCH_SIZE = 32 
MAX_LEN = 64 
CHECKPOINT = BASE_DIR / "checkpoints" 
LABELS = list(range(NUM_CLASSES))
TARGET_CLASS = 1




def load_dataset(train,val, generator):
    """
    Chuẩn bị dữ liệu huấn luyện 
    """
    vocab = Vocab(min_freq=2)
    vocab.build_vocab(train["sentence"].tolist())
    train_dataset = SentimentBiLSTMDataset(train["sentence"], train["sentiment"],vocab,max_len=MAX_LEN)
    val_dataset = SentimentBiLSTMDataset(val["sentence"], val["sentiment"],vocab,max_len=MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True, generator= generator)
    val_loader = DataLoader(val_dataset, batch_size = BATCH_SIZE, shuffle = False)
    return train_loader,val_loader,vocab

def weight_cri(alpha = 0.5,mode = "power"): 
    """
    setup weight and criterion 
    """
    class_weight = get_class_weights(labels= train["sentiment"],num_classes= NUM_CLASSES,device= DEVICE,method = mode,alpha = alpha)
    criterion = nn.CrossEntropyLoss(weight= class_weight)
    return class_weight, criterion

def wandb_init(seed,lr,dropout,alpha,mode,epoch,batch_size,num_layers,reinit = False): 
    """
    khởi động wandB 
    """
    return wandb.init(
            project = "sentiment_predict",
            name = f"BiLSTM_num_layers_{num_layers}_{seed}_{lr}_{dropout}_earlystop_weight_cls:{alpha}_{mode}",
            config= {"learning_rate": lr, "epochs": epoch, "batch_size": batch_size,"architecture": "bilstm","seed":seed,"dropout": dropout, "method":mode,"alpha":alpha,"num_layers": num_layers },
            reinit = reinit,
            notes = f"seeds=[42,125,2027], wd=0.06, patience=4, num_layers={num_layers}, lr={lr}, dropout={dropout}",
            settings=wandb.Settings(silent=True),
        )
def wandb_log(epoch,avg_train_loss,avg_val_loss,macro_f1_train,macro_f1_val,f1_train_cls,f1_val_cls,current_lr):
    """
    ghi log lên wandB
    """
    return  wandb.log({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "train_macro_f1": macro_f1_train,
        "val_macro_f1": macro_f1_val,
        "train_f1_cls_1": f1_train_cls,
        "val_f1_cls_1": f1_val_cls,
        "lr": current_lr
        })  

def save_best_checkpoint(macro_f1_val,model,optimizer,epoch,avg_val_loss,num_layers,seed,dropout):
    """
    Lưu Checkpoint của mô hình tốt nhất 
    """
    global best_score, lr  
    if macro_f1_val > best_score: 
        best_score = macro_f1_val
        save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                avg_val_loss,
                macro_f1_val,
                dropout,
                str(CHECKPOINT / f"bilstm_lyr{num_layers}_seed{seed}_dr{dropout}_lr{lr}.pt")
            )
        torch.save(model.state_dict(), str(CHECKPOINT / "weight_model" / f"bilstm_lyr{num_layers}_seed{seed}_dr{dropout}_lr{lr}.pt"))
        print(f"Saved best model | Macro F1: {best_score:.4f}")

def clean_cache(model,optimizer,scheduler): 
    """
    Làm sạch cache cho phiên train tiếp theo
    - Đóng phiên của wandB 
    - xóa model khỏi cache 
    - xóa opimizer khỏi cache
    - xóa scheduler khỏi cache
    - xóa Cuda hiện có
    """
    wandb.finish()
    del model
    del optimizer
    del scheduler
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Hoàn Thành")

def train_model(vocab,drop_out,train_loader,lr,warmup_steps,val_loader,num_layers ):
    """
    Huấn luyện Mô Hình BiLSTM 
    """
    list_f1_train_cls = []
    list_f1_val_cls = []
    best_val_preds, best_val_targets = [], []
    global alpha,mode, criterion,train_loss, val_loss,list_f1_train,list_f1_val,list_lr,early_stop,best_score,seed
    model = SentimentBilstm(
        vocab_size= len(vocab),
        embedding_dim= 128,
        hidden_size= 128,
        num_layers= num_layers ,
        num_classes= NUM_CLASSES,
        padding_idx= vocab.word2idx["<pad>"],
        dropout= drop_out
    )
    model.to(DEVICE)
    total_steps = len(train_loader) * EPOCHS
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.06)
    scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    wandbinit = trace_log(wandb_init,seed,lr,drop_out,alpha,mode,EPOCHS,BATCH_SIZE,num_layers,True)
    for epoch in range(EPOCHS):
        total_train_loss = 0
        val_f1_score = []
        train_preds = []
        train_targets = []

        print(f"\n---- Epoch {epoch + 1} / {EPOCHS} ---") 
        model.train()
        for batch in tqdm(train_loader, desc= "TRAINNING", colour="#a6de9b"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids = input_ids)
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
            print("\n")
            for batch in tqdm(val_loader,desc = 'ĐÁNH GIÁ', colour = "#72b386"):
                input_ids = batch['input_ids'].to(DEVICE)
                labels = batch["labels"].to(DEVICE)
                outputs = model(input_ids = input_ids)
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
        if macro_f1_val > best_score:
            best_val_preds = val_preds.copy()
            best_val_targets = val_targets.copy()
        trace_log(save_best_checkpoint,macro_f1_val,model,optimizer,epoch,avg_val_loss,num_layers,seed,drop_out)
        print(f"\nTrain Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Train Marco-F1: {macro_f1_train:.4f} | Val Macro-F1: {macro_f1_val:.4f}")
        print(f"\nTrain F1 class 1: {f1_train_cls} | Val F1 class 1: {f1_val_cls}")

        list_f1_train.append(macro_f1_train)
        list_f1_val.append(macro_f1_val)
        list_f1_train_cls.append(f1_train_cls)
        list_f1_val_cls.append(f1_val_cls)
        current_lr = scheduler.get_last_lr()[0]
        list_lr.append(current_lr)

        wandblog = trace_log(wandb_log,epoch,avg_train_loss,avg_val_loss,macro_f1_train,macro_f1_val,f1_train_cls,f1_val_cls,current_lr)

        early_stop(macro_f1_val)
        if early_stop.early_stop:
            print("Train_stopped early")
            break
    report = classification_report(best_val_targets, best_val_preds, digits=4,output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    wandb.log({"classification_report": wandb.Table(dataframe = report_df.reset_index())})
    print("\n=== BÁO CÁO ĐÁNH GIÁ CHI TIẾT ===")
    print(classification_report(best_val_targets, best_val_preds, digits=4))
    print("\n==== Confusion matrix========")
    print(confusion_matrix(best_val_targets,best_val_preds))
    wandb.log({
    "confusion_matrix": wandb.plot.confusion_matrix(
        preds=val_preds,
        y_true=val_targets,
        class_names=["Neg", "Neu", "Pos"],
    )
    })
    trace_log(clean_cache,model,optimizer,scheduler)

if __name__ == "__main__": 

    patience = 4 
    alpha = 0.5 
    mode = "power"
    num_layers = 3
    train,val,_ = trace_log(load_data)
    weight,criterion = trace_log(weight_cri,alpha,mode)
    for seed in SEED: 
        set_seed(seed)
        print(f"=======SEED: {seed}==========")
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader,val_loader,vocab = trace_log(load_dataset,train,val,generator)
        for dropout in DROP_OUT:
            print(f"\n =======DROPOUT: {dropout}==========")
            for lr in LEARNING_RATE: 
                best_score = 0
                early_stop = EarlyStopping(patience= patience, min_delta= 0.001)

                list_f1_train = []
                list_f1_val = []
                train_loss = []
                val_loss = []
                list_lr = []
                total_steps = len(train_loader) * EPOCHS
                warmup_steps = int(0.1 * total_steps)  # Warmup 10% tổng số steps
                print(f"\n========== EXPERIMENT LR: {lr} ==========")
                trace_log(train_model,vocab,dropout,train_loader,lr,warmup_steps,val_loader,num_layers)

    del criterion
    print("Training completed!")




