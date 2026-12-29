import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path 
import sys 
BASE_DIR = Path(__file__).parent.parent.parent.resolve()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from src.models.bilstm_sentiment import SentimentBilstm
from src.preprocessing.bilstm_vocab import Vocab
from features.load_data import load_data 

train,_,_ =load_data()
# 1. Build vocab CHỈ từ tập train
vocab = Vocab(min_freq=2)
vocab.build_vocab(train["sentence"].tolist())
print(f"Tổng số từ trong vocab: {len(vocab)}")


# 2. Viết Dataset dùng vocab vừa tạo
class SentimentBiLSTMDataset(Dataset):
  """
  Chuyển đổi từ vận văn bản thành vector phù hợp đầu vào của mô hình bilstm 
  """

  def __init__(self, texts, labels, vocab, max_len=64):
    self.texts = list(texts)
    self.labels = list(labels)
    self.vocab = vocab
    self.max_len = max_len

  def __len__(self):
    return len(self.texts)

  def __getitem__(self, idx):
    input_ids = self.vocab.encode(self.texts[idx], max_len=self.max_len)
    label = self.labels[idx]
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(label, dtype=torch.long),
    }


