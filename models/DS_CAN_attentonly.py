import torch.nn as nn
import torch.nn.functional as F
import torch


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        # Project and split into heads
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)

        # Apply attention to values
        attn_output = torch.matmul(attn_probs, v)

        # Combine heads and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.out_proj(attn_output)


class Encoder(nn.Module):
    def __init__(self, in_feat, out_feat):
        super(Encoder, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=in_feat, out_channels=out_feat, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=out_feat, out_channels=out_feat, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=out_feat, out_channels=out_feat, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        return out.mean(dim=-1)  # [batch, channels]


# class CAGE(nn.Module):
#     def __init__(self, n_feat, n_cls, proj_dim=0):
#         super(CAGE, self).__init__()
#         self.proj_dim = proj_dim
#         self.enc_A = Encoder(n_feat, 64)
#         self.enc_G = Encoder(n_feat, 64)
#
#         # Attention components
#         self.attention = nn.Sequential(
#             nn.Linear(128, 128),
#             nn.ReLU(),
#             MultiHeadAttention(embed_dim=128, num_heads=4),
#             nn.LayerNorm(128),
#             nn.Dropout(0.3)
#         )
#
#         if self.proj_dim > 0:
#             self.proj_A = nn.Linear(64, proj_dim, bias=False)
#             self.proj_G = nn.Linear(64, proj_dim, bias=False)
#
#         self.temperature = nn.Parameter(torch.tensor([0.07]), requires_grad=True)
#
#         self.classifier = nn.Sequential(
#             nn.BatchNorm1d(128),
#             nn.Dropout(0.5),
#             nn.Linear(128, 256),
#             nn.ReLU(),
#             nn.BatchNorm1d(256),
#             nn.Dropout(0.5),
#             nn.Linear(256, n_cls)
#         )
#
#     def forward(self, x_accel, x_gyro, return_feat=False):
#         # Feature extraction
#         f_accel = self.enc_A(x_accel)  # [batch, 64]
#         f_gyro = self.enc_G(x_gyro)  # [batch, 64]
#
#         # Feature fusion with attention
#         combined = torch.cat([f_accel, f_gyro], dim=1)  # [batch, 128]
#         attended = self.attention(combined.unsqueeze(1)).squeeze(1)  # [batch, 128]
#
#         # Classification
#         cls_output = self.classifier(attended)
#
#         # SSL projections
#         if self.proj_dim > 0:
#             e_accel = self.proj_A(f_accel)
#             e_gyro = self.proj_G(f_gyro)
#         else:
#             e_accel = f_accel
#             e_gyro = f_gyro
#
#         # SSL logits
#         ssl_logits = torch.mm(F.normalize(e_accel), F.normalize(e_gyro).T) * torch.exp(self.temperature)
#
#         if return_feat:
#             return ssl_logits, cls_output, (F.normalize(e_accel), F.normalize(e_gyro))
#         return ssl_logits, cls_output
#
#     def freeze_enc(self):
#         for param in self.enc_A.parameters():
#             param.requires_grad = False
#         for param in self.enc_G.parameters():
#             param.requires_grad = False


class DS_CAN_attentonly(nn.Module):
    def __init__(self, n_feat, n_cls, proj_dim=0):
        super(DS_CAN_attentonly, self).__init__()
        self.proj_dim = proj_dim
        self.enc_A = Encoder(n_feat, 64)
        self.enc_G = Encoder(n_feat, 64)

        # Attention components (maintain original structure)
        self.attention = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            MultiHeadAttention(embed_dim=128, num_heads=4),
            nn.LayerNorm(128),
            nn.Dropout(0.3)
        )

        if self.proj_dim > 0:
            self.proj_A = nn.Linear(64, proj_dim, bias=False)
            self.proj_G = nn.Linear(64, proj_dim, bias=False)

        self.temperature = nn.Parameter(torch.tensor([0.07]), requires_grad=True)

        # Classifier (maintain original structure)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            nn.Linear(256, n_cls)
        )

    def forward(self, x_accel, x_gyro, return_feat=False):
        # Feature extraction
        f_accel = self.enc_A(x_accel)  # [batch, 64]
        f_gyro = self.enc_G(x_gyro)  # [batch, 64]

        # Feature fusion with attention (maintain original structure)
        combined = torch.cat([f_accel, f_gyro], dim=1)
        attended = self.attention(combined.unsqueeze(1)).squeeze(1)

        # Classification
        cls_output = self.classifier(attended)

        # SSL projections
        if self.proj_dim > 0:
            e_accel = self.proj_A(f_accel)
            e_gyro = self.proj_G(f_gyro)
        else:
            e_accel = f_accel
            e_gyro = f_gyro

        # Improved contrastive learning section
        features = torch.cat([e_accel, e_gyro], dim=0)  # [2*batch, proj_dim]
        features = F.normalize(features, dim=1)

        # Calculate full similarity matrix (including cross-modal and same-modal)
        ssl_logits = torch.mm(features, features.T) * torch.exp(self.temperature)

        # Generate contrastive learning labels (diagonal as cross-modal positive samples)
        batch_size = e_accel.size(0)
        labels = torch.arange(batch_size, device=features.device)
        labels = torch.cat([labels + batch_size, labels])  # Positive sample correspondence

        if return_feat:
            return ssl_logits, cls_output, (e_accel, e_gyro)
        return ssl_logits, cls_output, labels

    def freeze_enc(self):
        for param in self.enc_A.parameters():
            param.requires_grad = False
        for param in self.enc_G.parameters():
            param.requires_grad = False

# Early fusion version (keep unchanged)
# class CAGE_EarlyFusion(nn.Module):
#     def __init__(self, n_feat, n_cls):
#         super(CAGE_EarlyFusion, self).__init__()
#         self.encoder = Encoder(n_feat, 128)
#         self.classifier = nn.Sequential(
#             nn.BatchNorm1d(128),
#             nn.Dropout(0.5),
#             nn.Linear(128, 256),
#             nn.ReLU(),
#             nn.BatchNorm1d(256),
#             nn.Dropout(0.5),
#             nn.Linear(256, n_cls)
#         )
#
#     def forward(self, x, return_feat=False):
#         out = self.encoder(x)
#         out = self.classifier(out)
#         return out

#
# if __name__ == "__main__":
#     model = CAGE_EarlyFusion(3, 6)
#     print(sum(p.numel() for p in model.parameters() if p.requires_grad))

if __name__ == "__main__":
    model = DS_CAN_attentonly(3, 6, 64)
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))