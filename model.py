import torch
import torch.nn as nn
import torchvision.models as models

class MSCT_trans(nn.Module):
    """
    Proper CNN -> token Transformer hybrid for US classification.
    - CNN backbone (MobileNetV2 features) outputs [B, C, H, W]
    - Feature map -> tokens: [B, N, C]
    - TransformerEncoder with batch_first=True
    - CLS token classification
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        num_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_tokens: int = 256,   # should be >= H*W for your input size
        use_cls_token: bool = True
    ):
        super().__init__()

        # -----------------------------
        # 1) CNN Backbone (MobileNetV2)
        # -----------------------------
        weights = "IMAGENET1K_V1" if pretrained else None
        self.cnn = models.mobilenet_v2(weights=weights).features
        self.cnn_out_dim = 1280

        # -----------------------------
        # 2) Transformer Encoder
        # -----------------------------
        self.use_cls_token = use_cls_token

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.cnn_out_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,          # IMPORTANT
            activation="gelu",
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # -----------------------------
        # 3) Positional embedding + CLS
        # -----------------------------
        self.max_tokens = max_tokens

        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.cnn_out_dim))
            # +1 for cls token
            self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens + 1, self.cnn_out_dim))
        else:
            self.cls_token = None
            self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, self.cnn_out_dim))

        self.pos_drop = nn.Dropout(dropout)

        # -----------------------------
        # 4) Classification head
        # -----------------------------
        self.norm = nn.LayerNorm(self.cnn_out_dim)
        self.fc = nn.Linear(self.cnn_out_dim, num_classes)

        # init parameters (important for stability)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.use_cls_token:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        """
        x: [B, 3, H, W]
        """

        # CNN: [B, 1280, Hf, Wf]
        x = self.cnn(x)
        B, C, Hf, Wf = x.shape

        # Flatten to tokens: [B, N, C] where N = Hf*Wf
        x = x.flatten(2).transpose(1, 2)  # [B, C, N] -> [B, N, C]
        N = x.shape[1]

        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, C]
            x = torch.cat((cls_tokens, x), dim=1)          # [B, 1+N, C]

            # Add positional embeddings (slice based on current N)
            if (N + 1) > (self.max_tokens + 1):
                raise ValueError(
                    f"Token length {N+1} exceeds max_tokens+1={self.max_tokens+1}. "
                    f"Increase max_tokens or reduce input resolution."
                )
            x = x + self.pos_embed[:, : (N + 1), :]
        else:
            if N > self.max_tokens:
                raise ValueError(
                    f"Token length {N} exceeds max_tokens={self.max_tokens}. "
                    f"Increase max_tokens or reduce input resolution."
                )
            x = x + self.pos_embed[:, :N, :]

        x = self.pos_drop(x)

        # Transformer: [B, 1+N, C] or [B, N, C]
        x = self.transformer(x)

        # Classification representation
        if self.use_cls_token:
            x = x[:, 0]                 # CLS token: [B, C]
        else:
            x = x.mean(dim=1)           # mean pooling over tokens: [B, C]

        x = self.norm(x)
        logits = self.fc(x)
        return logits
