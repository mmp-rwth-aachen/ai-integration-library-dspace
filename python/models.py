"""
models.py -- five reference sequence-regression architecture families.

These are standard, self-contained PyTorch modules used by the worked examples in this
repository. They demonstrate the full range of import/codegen behaviour the pipeline is
designed to handle:

    legacy_cnn        stacked 1-D conv + FC head        -> importNetworkFromPyTorch (ATEN custom layers)
    tcn               causal dilated TCN + residuals    -> importNetworkFromPyTorch (ATEN custom layers)
    gru               single GRU + linear head          -> importNetworkFromONNX     (built-in gruLayer)
    cnn_gru           conv front-end + GRU              -> importNetworkFromONNX     (built-in gruLayer)
    tiny_transformer  single encoder layer + head       -> importNetworkFromONNX     (custom encoder)

All families share the same I/O contract:
    input  : [batch, window, num_features]   (time-major within the window)
    output : [batch, window]                 (sequence-to-sequence; take the LAST step)

The learned weights that ship in the original research project are NOT part of this
repository. `make_synthetic_examples.py` instantiates these classes with random weights so
the pipeline is fully runnable without any proprietary data. To convert your own trained
model, either save a checkpoint in the format `build_from_ckpt` expects, or adapt
`export.py` to instantiate your own `nn.Module`.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class LegacyCNN1D(nn.Module):
    def __init__(self, num_features, window_size, dropout_rate,
                 channel_scale=1.0, fc_scale=1.0, kernel_pattern="7-5-3-3"):
        super().__init__()
        kmap = {"7-5-3-3": [7, 5, 3, 3], "5-5-3-3": [5, 5, 3, 3]}
        ks = kmap[kernel_pattern]
        c = [max(8, int(round(v * channel_scale))) for v in [64, 128, 64, 32]]
        fc = [max(16, int(round(v * fc_scale))) for v in [256, 128]]
        self.conv1 = nn.Conv1d(num_features, c[0], kernel_size=ks[0], padding=ks[0] // 2)
        self.bn1 = nn.BatchNorm1d(c[0])
        self.conv2 = nn.Conv1d(c[0], c[1], kernel_size=ks[1], padding=ks[1] // 2)
        self.bn2 = nn.BatchNorm1d(c[1])
        self.conv3 = nn.Conv1d(c[1], c[2], kernel_size=ks[2], padding=ks[2] // 2)
        self.bn3 = nn.BatchNorm1d(c[2])
        self.conv4 = nn.Conv1d(c[2], c[3], kernel_size=ks[3], padding=ks[3] // 2)
        self.bn4 = nn.BatchNorm1d(c[3])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(window_size * c[3], fc[0])
        self.fc2 = nn.Linear(fc[0], fc[1])
        self.fc3 = nn.Linear(fc[1], window_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.dropout(self.relu(self.bn1(self.conv1(x))))
        x = self.dropout(self.relu(self.bn2(self.conv2(x))))
        x = self.dropout(self.relu(self.bn3(self.conv3(x))))
        x = self.dropout(self.relu(self.bn4(self.conv4(x))))
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        return x


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        return x if self.chomp_size == 0 else x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding), nn.ReLU(), nn.BatchNorm1d(out_ch), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding), nn.ReLU(), nn.BatchNorm1d(out_ch), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNRegressor(nn.Module):
    def __init__(self, num_features, window_size, hidden_channels, num_levels, kernel_size, dropout_rate):
        super().__init__()
        layers = []
        in_ch = num_features
        for i in range(num_levels):
            layers.append(TemporalBlock(in_ch, hidden_channels, kernel_size, 2 ** i, dropout_rate))
            in_ch = hidden_channels
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        x = self.head(x)
        return x.squeeze(1)


class GRURegressor(nn.Module):
    def __init__(self, num_features, window_size, hidden_size, num_layers, dropout_rate, bidirectional):
        super().__init__()
        self.gru = nn.GRU(input_size=num_features, hidden_size=hidden_size, num_layers=num_layers,
                          dropout=dropout_rate if num_layers > 1 else 0.0,
                          batch_first=True, bidirectional=bidirectional)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout_rate)
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x):
        x, _ = self.gru(x)
        x = self.dropout(x)
        x = self.head(x).squeeze(-1)
        return x


class CNNGRURegressor(nn.Module):
    def __init__(self, num_features, window_size, conv_channels, conv_layers, kernel_size,
                 gru_hidden, gru_layers, dropout_rate):
        super().__init__()
        convs = []
        in_ch = num_features
        for _ in range(conv_layers):
            convs.extend([
                nn.Conv1d(in_ch, conv_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(conv_channels), nn.ReLU(), nn.Dropout(dropout_rate),
            ])
            in_ch = conv_channels
        self.conv = nn.Sequential(*convs)
        self.gru = nn.GRU(input_size=conv_channels, hidden_size=gru_hidden, num_layers=gru_layers,
                          dropout=dropout_rate if gru_layers > 1 else 0.0, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.head = nn.Linear(gru_hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        x, _ = self.gru(x)
        x = self.dropout(x)
        x = self.head(x).squeeze(-1)
        return x


class TinyTransformerRegressor(nn.Module):
    def __init__(self, num_features, window_size, d_model, nhead, num_layers, ff_mult, dropout_rate):
        super().__init__()
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, window_size, d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * ff_mult,
                                               dropout=dropout_rate, batch_first=True,
                                               activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout_rate)
        self.head = nn.Linear(d_model, 1)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        x = self.input_proj(x) + self.pos_embed[:, : x.shape[1], :]
        x = self.encoder(x)
        x = self.dropout(x)
        x = self.head(x).squeeze(-1)
        return x


# Representative architecture hyper-parameters for each family. These are model *topology*
# choices (sizes), not trained weights or data. Used by make_synthetic_examples.py.
EXAMPLE_ARCH = {
    "legacy_cnn":       {"channel_scale": 0.5, "fc_scale": 0.5, "kernel_pattern": "5-5-3-3", "dropout_rate": 0.288},
    "tcn":              {"hidden_channels": 16, "num_levels": 2, "kernel_size": 7,            "dropout_rate": 0.162},
    "gru":              {"hidden_size": 32, "num_layers": 1, "bidirectional": False,          "dropout_rate": 0.108},
    "cnn_gru":          {"conv_channels": 16, "conv_layers": 1, "kernel_size": 7,
                         "gru_hidden": 64, "gru_layers": 1,                                    "dropout_rate": 0.049},
    "tiny_transformer": {"d_model": 32, "nhead": 4, "num_layers": 1, "ff_mult": 2,            "dropout_rate": 0.082},
}


def build_from_ckpt(ckpt, nf=5, win=20):
    """Instantiate the correct nn.Module from a rich checkpoint dict.

    The checkpoint must carry ``params.model_family``, ``params.arch`` and
    ``params.dropout_rate`` (the format written by make_synthetic_examples.py, and used by
    the original research training pipeline). Returns ``(model, family)``.
    """
    p = ckpt["params"]
    fam = p["model_family"]
    a = p["arch"]
    dr = p["dropout_rate"]
    if fam == "legacy_cnn":
        m = LegacyCNN1D(nf, win, dr, float(a["channel_scale"]), float(a["fc_scale"]), str(a["kernel_pattern"]))
    elif fam == "tcn":
        m = TCNRegressor(nf, win, int(a["hidden_channels"]), int(a["num_levels"]), int(a["kernel_size"]), dr)
    elif fam == "gru":
        m = GRURegressor(nf, win, int(a["hidden_size"]), int(a["num_layers"]), dr, bool(a["bidirectional"]))
    elif fam == "cnn_gru":
        m = CNNGRURegressor(nf, win, int(a["conv_channels"]), int(a["conv_layers"]), int(a["kernel_size"]),
                            int(a["gru_hidden"]), int(a["gru_layers"]), dr)
    elif fam == "tiny_transformer":
        m = TinyTransformerRegressor(nf, win, int(a["d_model"]), int(a["nhead"]),
                                     int(a["num_layers"]), int(a["ff_mult"]), dr)
    else:
        raise ValueError(f"unknown family {fam!r}")
    return m, fam
