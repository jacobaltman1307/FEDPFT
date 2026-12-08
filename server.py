import numpy as np
from sklearn.metrics import f1_score
from classifier import Classifier
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import torch
# TODO: Simulate gathering GMMs from the 5 clients, sample them, and then train an MLP Classifier on them

seed = 159
clients = 5
epochs = 512
training = False
testing = True
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def makeLoader(X: np.ndarray, y: np.ndarray, batch_size:int = 256, shuffle: bool = True):
    dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def loadEmbeddings(path: str):
    data = np.load(path)
    return data["embeddings"], data["labels"]

def sampleGmms(num_clients: int, seed: int = 159, K: int | None = None):
    rng = np.random.default_rng(seed)
    synth_X = []
    synth_y = []
    suffix = f"_k{K}" if K is not None else ""

    for cid in range(num_clients):
        data = np.load(f"clientinfo/client_{cid}{suffix}_gaussians.npz")
        for c, w, m, cov, n in zip(
            data["classes"], data["weights"], data["means"], data["covariances"], data["n_samples"]
        ):
            w = w.astype(np.float64)
            w /= w.sum()
            comp = rng.choice(len(w), size=int(n), p=w)
            X = rng.normal(
                loc=m[comp].astype(np.float32),
                scale=np.sqrt(np.maximum(cov[comp].astype(np.float32), 0.0)),
            )
            synth_X.append(X)
            synth_y.append(np.full(int(n), int(c)))
    return np.vstack(synth_X), np.concatenate(synth_y)

def trainClassifier(X: np.ndarray, y: np.ndarray, epochs: int = 50, save_path: str | None = None):
    loader = makeLoader(X,y,batch_size=256,shuffle=True)
    net = Classifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=1e-4)

    net.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = net(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_X.size(0)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {running_loss / len(X):.4f}")
    if save_path:
        torch.save(net.state_dict(), save_path)
    return net

def evaluateClassifier(net: nn.Module, X_test: np.ndarray, y_test: np.ndarray):
    loader = makeLoader(X_test, y_test, batch_size=512, shuffle=False)
    net.eval()
    preds = []
    with torch.inference_mode():
        for batch_X, _ in loader:
            logits = net(batch_X.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    acc = (y_pred == y_test).mean()
    f1 = f1_score(y_test, y_pred, average="macro")
    return y_pred, acc, f1


def loadClassifier(path: str) -> nn.Module:
    net = Classifier().to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net


def runServer(mode: str, epochs: int = epochs, model_path: str = "classifier_fedpft.pt"):
    # Gather from clients +
    # Sample From GMMs +
    # Use the samples on MLP +
    # Test Classifier +
    # Get Results and metrics like f1 and accuracy/precision and against no sampling
    # sweep over K
    # Graph!

    test_X, test_y = loadEmbeddings("clientinfo/test_embeddings.npz")

    if mode == "train":
        synth_X, synth_y = sampleGmms(clients, seed=seed)
        net = trainClassifier(synth_X, synth_y, epochs=epochs, save_path=model_path)
        y_pred, acc, f1 = evaluateClassifier(net, test_X, test_y)
        print(f"FedPFT Acc: {acc:.4f} | F1 Score: {f1:.4f}")
        return y_pred, acc, f1

    elif mode == "train_oracle":
        raw_X, raw_y = loadEmbeddings("clientinfo/all_embeddings.npz")
        net = trainClassifier(raw_X, raw_y, epochs=epochs, save_path="classifier_oracle.pt")
        y_pred, acc, f1 = evaluateClassifier(net, test_X, test_y)
        print(f"Oracle Acc: {acc:.4f} | F1 Score: {f1:.4f}")
        return y_pred, acc, f1

    elif mode == "test":
        net = loadClassifier(model_path)
        y_pred, acc, f1 = evaluateClassifier(net, test_X, test_y)
        print(f"Test ({model_path}) -> Acc: {acc:.4f} | F1 Score: {f1:.4f}")
        return y_pred, acc, f1

    else:
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'train', 'train_oracle', or 'test'.")


if __name__ == "__main__":
    runServer(mode="train", epochs=40, model_path="classifier_full_40.pt")