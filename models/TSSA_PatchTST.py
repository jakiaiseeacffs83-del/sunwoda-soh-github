import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from einops import rearrange

from torch.nn import functional as F
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)



"""    
    论文地址：https://ieeexplore.ieee.org/abstract/document/10817647/
    论文题目：STMNet: Single-Temporal Mask-based Network for Self-Supervised Hyperspectral Change Detection （2025 一区TOP）
    中文题目：STMNet：基于单时相掩膜的自监督高光谱变化检测网络（2025 一区TOP）
    讲解视频：https://www.bilibili.com/video/BV1pzMLznEDV/
        局部混合模块（Local Mixing Module，LMM）：
            实际意义：①局部特征融合不足：传统卷积难以捕捉多方向局部细节（如边缘、纹理）。
                    ②冗余信息干扰：HSI光谱波段中存在噪声和无关信息，传统方法无法动态抑制冗余。
                    ③小目标与边缘检测弱：小尺度变化（如单棵植被、建筑边缘）因感受野限制易被漏检，需精细局部特征提取能力。
            实现方式：①多方向卷积：用3×7和7×3卷积提取水平、垂直方向局部特征，与原始特征相加，扩大感受野并保留多方向细节。
                    ②通道注意力：通过全局平均池化压缩空间维度，经 MLP和Swish激活生成通道权重，动态抑制冗余。
                    ③特征加权融合：将多方向卷积特征与通道权重相乘，聚焦局部空间特征。
            涨点以后如何写作？：【此部分 请务必看视频 视频更为详细】
"""

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class LMM(nn.Module):
    def __init__(self, channels):

        super(LMM, self).__init__()
        self.channels = channels
        dim = self.channels  # 特征维度，与通道数相同

        # 水平方向的卷积操作 - 使用3x7的长卷积核，保持空间尺寸不变
        # groups=dim表示使用深度可分离卷积，每个通道单独处理
        self.fc_h = nn.Conv2d(dim, dim, (3, 7), stride=1, padding=(1, 7 // 2), groups=dim, bias=False)
        # 垂直方向的卷积操作 - 使用7x3的长卷积核，保持空间尺寸不变
        self.fc_w = nn.Conv2d(dim, dim, (7, 3), stride=1, padding=(7 // 2, 1), groups=dim, bias=False)

        # 注意力权重生成网络，将特征映射到三个注意力系数
        self.reweight = Mlp(dim, dim // 2, dim * 3)

    def swish(self, x):
        """
        Swish激活函数实现
        """
        return x * torch.sigmoid(x)

    def forward(self, x):
        N, C, H, W = x.shape
        # 水平方向特征提取-使用水平长卷积核
        x_w = self.fc_h(x)
        # 垂直方向特征提取-使用垂直长卷积核
        x_h = self.fc_w(x)
        # 将水平特征、垂直特征和原始特征相加
        x_add = x_h + x_w + x

        # 全局平均池化，将空间维度压缩为1x1，保留通道信息
        att = F.adaptive_avg_pool2d(x_add, output_size=1)
        # 通过多层感知机生成注意力权重，将特征映射到3个通道组
        att = self.reweight(att).reshape(N, C, 3).permute(2, 0, 1)
        # 应用Swish激活函数处理注意力权重
        att = self.swish(att).unsqueeze(-1).unsqueeze(-1)

        # 根据注意力权重对三个特征进行加权融合
        x_att = x_h * att[0] + x_w * att[1] + x * att[2]
        return x_att

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

# class FlattenHead(nn.Module):
#     # 添加了通道独立
#     def __init__(self, n_vars, nf, target_window, channel_independence, head_dropout=0):
#         super().__init__()
#         self.n_vars = n_vars
#         self.target_window = target_window
#         self.channel_independence = channel_independence
        
#         if self.channel_independence==1:
#             self.linears = nn.ModuleList()
#             self.dropouts = nn.ModuleList()
#             self.flattens = nn.ModuleList()
#             for i in range(self.n_vars):
#                 self.flattens.append(nn.Flatten(start_dim=-2))
#                 self.linears.append(nn.Linear(nf, target_window))
#                 self.dropouts.append(nn.Dropout(head_dropout))
#         else:
#             self.flatten = nn.Flatten(start_dim=-2)
#             self.linear = nn.Linear(nf, target_window)
#             self.dropout = nn.Dropout(head_dropout)

#     def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
#         if self.channel_independence==1:
#             x_out = []
#             for i in range(self.n_vars):
#                 z = self.flattens[i](x[:, i, :, :])  # z: [bs x hidden_size * patch_num]
#                 z = self.linears[i](z)  # z: [bs x h]
#                 z = self.dropouts[i](z)
#                 x_out.append(z)
#             x = torch.stack(x_out, dim=1)  # x: [bs x nvars x h]
#         else:
#             x = self.flatten(x)
#             x = self.linear(x)
#             x = self.dropout(x)
#         return x

class TSSA(nn.Module):

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., **kwargs):
        super().__init__()

        self.heads = num_heads

        self.attend = nn.Softmax(dim=1)
        self.attn_drop = nn.Dropout(attn_drop)

        self.qkv = nn.Linear(dim, dim, bias=qkv_bias)

        self.temp = nn.Parameter(torch.ones(num_heads, 1))

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(proj_drop)
        )

    def forward(self, x):
        w = rearrange(self.qkv(x), 'b n (h d) -> b h n d', h=self.heads)

        b, h, N, d = w.shape

        w_normed = torch.nn.functional.normalize(w, dim=-2)
        w_sq = w_normed ** 2

        # Pi from Eq. 10 in the paper
        Pi = self.attend(torch.sum(w_sq, dim=-1) * self.temp)  # b * h * n
        self.Pi = Pi # STORE FOR VISUALIZATION

        dots = torch.matmul((Pi / (Pi.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-2), w ** 2)
        attn = 1. / (1 + dots)
        attn = self.attn_drop(attn)

        out = - torch.mul(w.mul(Pi.unsqueeze(-1)), attn)

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)



class Model(nn.Module):
    """
    Paper link: https://arxiv.org/pdf/2211.14730.pdf
    """

    def __init__(self, configs, patch_len=16, stride=8):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.sigmod=nn.Sigmoid()
        padding = stride
        self.llm = LMM(channels=configs.dec_in) # 声明LLM
        self.TSSA = TSSA(configs.d_model)  # 声明TSSA
        # patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # Prediction Head
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    # configs.channel_independence,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.seq_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'classification':
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                self.head_nf * configs.enc_in, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        #x_enc = to_4d(x_enc, 4, 4)  # 指定高宽 h*w =n
        # 将数据转化为四维度，放到图卷积中进行处理
        #x_enc = self.llm(x_enc)
        # 经过LLM模块处理输出
        #x_enc = to_3d(x_enc)
        # 换为原来的维度
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]

        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out= self.TSSA(enc_out) #插入TSSA
        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.TSSA(enc_out) # 补充 TSSA 算子，确保特征提取与预测任务一致

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.TSSA(enc_out) # 补充 TSSA 算子，确保特征提取与预测任务一致

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.TSSA(enc_out) # 引入 TSSA 算子，升级为 Patch+TSSA 模型

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        output = self.flatten(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
