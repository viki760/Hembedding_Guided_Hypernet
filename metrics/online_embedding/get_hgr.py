import torch
import torch.nn as nn
import torch.nn.functional as F
import gc

def get_hgr_correlation(x, y, config, device='cpu'):
    class DualFullyConnectedModel(nn.Module):
        def __init__(self, input_size_x, input_size_y, hidden_size, output_size_k):
            super(DualFullyConnectedModel, self).__init__()
            self.fc_x = nn.Sequential(
                nn.Linear(input_size_x, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size_k)
            )

            self.fc_y = nn.Sequential(
                nn.Linear(input_size_y, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size_k)
            )

        def forward(self, x, y):
            x, y = x.to(torch.float), y.to(torch.float)
            out_x = self.fc_x(x)
            out_x = F.normalize(out_x, p=2, dim=1)

            out_y = self.fc_y(y)
            out_y = F.normalize(out_y, p=2, dim=1)

            return out_x, out_y

    class InnerProductLoss(nn.Module):
        def __init__(self):
            super(InnerProductLoss, self).__init__()

        def forward(self, vec1, vec2):
            loss = -torch.sum(vec1 * vec2, dim=1).mean()
            return loss

    x = x.view(x.size(0), -1)
    input_size_x = x.shape[-1]
    input_size_y = y.shape[-1]
    hidden_size = config.temb_size * 2
    output_size_k = config.temb_size
    learning_rate = config.HGR_learning_rate
    epochs = config.HGR_epochs

    x = x.to(device)
    y = y.to(device)

    model = DualFullyConnectedModel(input_size_x, input_size_y, hidden_size, output_size_k).to(device)
    criterion = InnerProductLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()

        # forward pass
        out_x, out_y = model(x, y)
        loss = criterion(out_x, out_y)

        # backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

    del x, y, out_x, out_y, optimizer, criterion, model
    gc.collect()
    return -loss

# test the function
if __name__ == "__main__":
    # mock data
    nsample = 32
    w, h, c = 28, 28, 1
    nclass = 10
    x = torch.randn(nsample, c, h, w)  # [nsample, c, h, w]
    y = torch.randn(nsample, nclass)   # [nsample, nclass]

    # configuration
    config = {
        'input_channels_x': c,
        'input_size_y': nclass,
        'hidden_size': 16,
        'output_size_k': 5,
        'image_size': w,
        'learning_rate': 0.001,
        'epochs': 10
    }

    # get HGR correlation
    hgr_correlation = get_hgr_correlation(x, y, config)
