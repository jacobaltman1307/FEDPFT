import sklearn as sk
import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
import torch
from transformers import AutoTokenizer, AutoModel
import os

# Client 1 - 0, 1, 2, 6, 5
# Client 2 - 2, 4, 5, 8, 6
# Client 3 - 3, 4, 6, 0, 1, 7
# Client 4 - 5, 7, 8, 3, 0, 2, 6
# Client 5 - 0, 1, 3, 5

seed = 159
clients = 5

client0 = [0, 1, 2, 6, 5]
client1 = [2, 4, 5, 8, 6]
client2 = [3, 4, 6, 0, 1, 7]
client3 = [5, 7, 8, 3, 0, 2, 6]
client4 = [0, 1, 3, 5]

client_list = (client0, client1, client2, client3, client4)


def makeEmbedding():
    tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    df = pl.read_csv("Dataset/covid_variants/train.csv")
    df = df.drop_nulls(subset=["sequence","label"])
    
    embeddings = EmbedDNA(df["sequence"], tokenizer,model,device, batch_size=32,)
        
    os.makedirs("clientinfo", exist_ok=True)
    np.savez(
        "clientinfo/all_embeddings.npz",
        embeddings=embeddings,
        labels=df["label"],
        )
    
def EmbedDNA(sequences: pl.Series, tokenizer, model, device, batch_size: int = 32,) -> np.ndarray: #Mini batched because i don't have a 16GB grapics card, only a RTX 4070
    seqs = sequences.to_list()
    all_embeddings = []

    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start : start + batch_size]
            encoded = tokenizer(batch, return_tensors = "pt", padding=True, truncation=True,).to(device)
            
            hidden_states = model(**encoded)[0] # [B, sequence_length, 768]

            mask = encoded["attention_mask"].unsqueeze(-1).float()
            summed = (hidden_states * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean_embedding = (summed / counts).cpu().numpy()

            all_embeddings.append(mean_embedding)
        return np.vstack(all_embeddings)
    
def splitEmbedding(client_list: list, embedding_path: str, seed: int = 159):
    data = np.load(embedding_path)

    embeddings = data["embeddings"]
    labels = data["labels"]

    all_classes = set(np.unique(labels).tolist())
    if all_classes != set().union(*client_list):
        raise ValueError("Not all classes are present")

    
    rng = np.random.default_rng(seed=seed)
    client_indicies = [[] for _ in range(len(client_list))]

    for c in sorted(all_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)

        assigned = [cid for cid, classes in enumerate(client_list) if c in classes]
        chunks = np.array_split(idx, len(assigned))

        for cid, chunk in zip(assigned, chunks):
            client_indicies[cid].append(chunk)

    for cid, chunks in enumerate(client_indicies):
        idx = np.concatenate(chunks)
        rng.shuffle(idx)

        np.savez(
            f"clientinfo/client_{cid}_embeddings.npz",
            embeddings=embeddings[idx],
            labels=labels[idx],
            clientID=cid,
        )

def CalculateLabelNumbers(df: pl.DataFrame):
    labels = df["label"].to_numpy()

    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)
    return probabilities

def calculateSkew(embedding_path: str, num_clients: int = clients):
    global_labels = np.load(embedding_path)["labels"].astype(np.int64)
    num_classes = int(global_labels.max()) + 1

    global_counts = np.bincount(global_labels, minlength=num_classes)
    P_global = global_counts / global_counts.sum()

    print("=== Global Class Counts & Label Distribution ===")
    print(f"Total samples: {int(global_counts.sum())}")
    for c in range(num_classes):
        print(f"  Class {c}: {int(global_counts[c]):5d} ({P_global[c]:.4f})")

    all_counts = []
    all_distributions = []
    jsd_train = []
    tvd_train = []

    print("\n=== Per-Client Class Counts, Label Distributions & Skew ===")
    for cid in range(num_clients):
        client_labels = np.load(f"clientinfo/client_{cid}_embeddings.npz")["labels"].astype(np.int64)
        client_counts = np.bincount(client_labels, minlength=num_classes)
        P_client = client_counts / client_counts.sum()

        jsd = jensenshannon(P_client, P_global, base=2) ** 2
        tvd = 0.5 * np.abs(P_client - P_global).sum()

        all_counts.append(client_counts)
        all_distributions.append(P_client)
        jsd_train.append(jsd)
        tvd_train.append(tvd)

        counts_str = ", ".join(f"{c}:{int(client_counts[c])}" for c in range(num_classes))
        dist_str = ", ".join(f"{c}:{P_client[c]:.3f}" for c in range(num_classes))
        print(f"Client {cid} (N={int(client_counts.sum())}) -> JSD: {jsd:.6f}, TVD: {tvd:.6f}")
        print(f"  Counts: [{counts_str}]")
        print(f"  Dist:   [{dist_str}]")

    mean_jsd = float(np.mean(jsd_train))
    mean_tvd = float(np.mean(tvd_train))
    print(f"\nMean JSD: {mean_jsd:.6f}, Mean TVD: {mean_tvd:.6f}")

    os.makedirs("clientinfo", exist_ok=True)
    np.savez(
        "clientinfo/skew.npz",
        global_counts=global_counts,
        global_distribution=P_global,
        client_counts=np.stack(all_counts),
        client_distributions=np.stack(all_distributions),
        jsd=np.array(jsd_train),
        tvd=np.array(tvd_train),
        mean_jsd=mean_jsd,
        mean_tvd=mean_tvd,
    )

embedding_path = "clientinfo/all_embeddings.npz"

if not os.path.isfile(embedding_path):
    makeEmbedding()

splitEmbedding(client_list, embedding_path)
calculateSkew(embedding_path, len(client_list))


