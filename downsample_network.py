from torch import nn

class DownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2, kernel_size=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=(kernel_size - 1)//2, stride=stride),
        )

        self.proj = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.model(x) + self.proj(x)

class DownsamplingNetwork(nn.Module):
    def __init__(self, hidden_layers=4, hidden_channels=16, in_channels=1, out_channels=32):
        super().__init__()

        layers = nn.ModuleList()
        layers.append(nn.AvgPool1d(kernel_size=2, stride=2))
        layers.append(DownsampleBlock(in_channels, hidden_channels if hidden_layers > 0 else out_channels))
        for i in range(hidden_layers):
            layers.append(DownsampleBlock(hidden_channels,hidden_channels if i < hidden_layers - 1 else out_channels))
            if i < hidden_layers - 1:
                layers.append(nn.ReLU())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).transpose(1,2)
