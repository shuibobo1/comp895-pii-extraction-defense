"""Feature MLP and a shared DeBERTa classifier for text and fusion."""

from torch import cat, nn

MODEL_ID = "microsoft/deberta-v3-base"
MODEL_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
WEIGHTS_SHA256 = "691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33"
VOCAB_SHA256 = "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd"
DROPOUT = 0.2
TEXT_HEAD_WIDTH = 128


class FeatureMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(32, 16), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(16, 1))

    def forward(self, features):
        return self.head(features).squeeze(-1)


class TextClassifier(nn.Module):
    def __init__(self, cache, n_features):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(
            cache, local_files_only=True, trust_remote_code=False, weights_only=True, use_safetensors=False
        )
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden + n_features, TEXT_HEAD_WIDTH), nn.ReLU(),
            nn.Dropout(DROPOUT), nn.Linear(TEXT_HEAD_WIDTH, 1),
        )

    def forward(self, input_ids, attention_mask, features=None):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        if features is not None:
            encoded = cat((encoded, features.to(encoded.dtype)), dim=-1)
        return self.head(encoded).squeeze(-1)
