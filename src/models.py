import torch
import torch.nn as nn
import math
import config


class PositionalEncoding(nn.Module):
    """Standard Sinusoidal Positional Encoding."""
    def __init__(self, d_model, dropout=0.1, max_len=config.MAX_SEQ_LENGTH):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class InputEmbedding(nn.Module):
    """Embeds input patches (yearly data)."""
    def __init__(self, num_numerical_features, d_model):
        super(InputEmbedding, self).__init__()
        self.num_numerical_features = num_numerical_features
        
        self.projection = nn.Linear(num_numerical_features, d_model)
        self.d_model = d_model

    def forward(self, numerical_x):
        batch_size, seq_len, _ = numerical_x.shape
    
        projected_output = self.projection(numerical_x)
        return projected_output * math.sqrt(self.d_model)


class PretrainingTransformer(nn.Module):
    """
    Transformer with full reconstruction decoder for numerical features.
    Similar to BERT's masked language modeling approach.
    """
    def __init__(self, num_numerical_features, d_model, n_heads, 
                 num_encoder_layers, dim_feedforward, dropout, max_seq_len):
        super(PretrainingTransformer, self).__init__()

        self.input_embedding = InputEmbedding(
            num_numerical_features, d_model
        )
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Decoder heads for reconstruction
        # 1. Numerical features reconstruction head
        self.numerical_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_numerical_features)
        )

        self.d_model = d_model
        self.num_numerical_features = num_numerical_features
        self.init_weights()

    def init_weights(self):
        for module in [self.input_embedding, self.numerical_head]:
            for name, param in module.named_parameters():
                if 'weight' in name and param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def forward(self, numerical_src, src_padding_mask=None):
        """
        Args:
            numerical_src: [batch_size, seq_len, num_numerical_features]
            src_padding_mask: [batch_size, seq_len] - True for valid data, False for padding
        
        Returns:
            dict with 'numerical' reconstructions
        """
        # 1. Embed input
        x = self.input_embedding(numerical_src)
        x = self.pos_encoder(x)

        # 2. Transformer encoder
        if src_padding_mask is not None:
            transformer_padding_mask = ~src_padding_mask
        else:
            transformer_padding_mask = None
            
        encoder_output = self.transformer_encoder(
            x, src_key_padding_mask=transformer_padding_mask
        )
        
        # 3. Reconstruct all features using decoder heads
        # Numerical reconstruction
        numerical_reconstruction = self.numerical_head(encoder_output)
        
        return {
            'numerical': numerical_reconstruction,
        }
    

    

class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_p=0.2):
        super(MLPModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(p=dropout_p)

        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(p=dropout_p)

        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(p=dropout_p)

        self.fc4 = nn.Linear(hidden_size, hidden_size)
        self.relu4 = nn.ReLU()
        self.dropout4 = nn.Dropout(p=dropout_p)

        self.fc5 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        x: (batch_size, input_size)
        """
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        x = self.relu3(x)
        x = self.dropout3(x)

        x = self.fc4(x)
        x = self.relu4(x)
        x = self.dropout4(x)

        x = self.fc5(x)

        return x
