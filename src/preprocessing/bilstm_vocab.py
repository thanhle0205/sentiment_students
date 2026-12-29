from collections import Counter


class Vocab:

  def __init__(self, min_freq: int = 2):
    self.min_freq = min_freq
    # Luôn cố định 2 token đặc biệt ở index 0 và 1
    self.PAD_TOKEN = "<pad>"
    self.UNK_TOKEN = "<unk>"

    self.word2idx = {
        self.PAD_TOKEN: 0,
        self.UNK_TOKEN: 1,
    }
    self.idx2word = {
        0: self.PAD_TOKEN,
        1: self.UNK_TOKEN,
    }

  def build_vocab(self, texts: list[str]):
    """Xây dựng từ điển từ danh sách câu (CHỈ truyền tập train)."""
    counter = Counter()
    for text in texts:
      tokens = str(text).lower().strip().split()
      counter.update(tokens)

    for word, freq in counter.items():
      if freq >= self.min_freq and word not in self.word2idx:
        idx = len(self.word2idx)
        self.word2idx[word] = idx
        self.idx2word[idx] = word

  def encode(self, text: str, max_len: int = 64) -> list[int]:
    """Chuyển 1 câu văn bản thành list ID có độ dài cố định max_len."""
    tokens = str(text).lower().strip().split()
    unk_idx = self.word2idx[self.UNK_TOKEN]
    pad_idx = self.word2idx[self.PAD_TOKEN]

    ids = [self.word2idx.get(token, unk_idx) for token in tokens]

    # Truncation (cắt nếu dài hơn max_len)
    if len(ids) > max_len:
      ids = ids[:max_len]
    # Padding (đệm thêm số 0 nếu ngắn hơn max_len)
    else:
      ids += [pad_idx] * (max_len - len(ids))

    return ids

  def __len__(self):
    return len(self.word2idx)