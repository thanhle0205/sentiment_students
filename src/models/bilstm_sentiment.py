import torch
import torch.nn as nn 

class SentimentBilstm(nn.Module):
    def __init__(
            self,
            vocab_size : int,
            embedding_dim: int = 128,
            hidden_size: int = 128,
            num_layers: int = 2,
            num_classes : int = 3,
            dropout: int = 0.3,
            padding_idx: int = 0
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = embedding_dim,
            padding_idx = padding_idx 
        )

        self.bilstm = nn.LSTM(
            input_size = embedding_dim,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True, 
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self,input_ids):
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        lstm_out, (hn,cn) = self.bilstm(embedded)

        forward_last = hn[-2, : , :]
        backward_last = hn[-1, :, :]

        features = torch.cat(
            (forward_last,backward_last), dim = 1
        )

        features = self.dropout(features)
        logits = self.fc(features)
        return logits 
