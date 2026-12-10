import torch
import torch.nn.functional as F


def train(model, loader, optimizer):
    model.train()
    total_loss = 0

    for batch in loader:
        optimizer.zero_grad()

        out = model(
            batch.x,
            batch.edge_index,
            batch.batch
        )

        loss = F.cross_entropy(out, batch.y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    val_running_loss = 0.0

    for batch in loader:
        out = model(
            batch.x,
            batch.edge_index,
            batch.batch
        )
        loss = F.cross_entropy(out, batch.y)
        val_running_loss += loss.item() * batch.num_graphs

        predictions = out.argmax(dim=1)
        correct += (predictions == batch.y).sum().item()
        total_graphs = len(loader.dataset)
    avg_loss = val_running_loss / total_graphs
    accuracy = correct / total_graphs
    return avg_loss, accuracy