import sklearn as sk
import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.mixture import GaussianMixture as GMM

seed = 159
clients = 5

tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

def CalculateLabelNumbers(df: pl.DataFrame):
    labels = df["label"].to_numpy()

    values, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)

    distribution = dict(zip(values,probabilities))

    return distribution, counts

#def CalculateSkew(df: pl.DataFrame):
    
def EmbedDNA(sequences: pl.Series, batch_size: int = 32) -> np.ndarray: #Mini batched because i don't have a 16GB grapics card, only a RTX 4070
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






df = pl.read_csv("Dataset\\covid_variants\\train.csv")
df = df.drop_nulls(subset=["sequence","label"])

client_splits = (
    df.sample(fraction=1.0, shuffle=True, seed=seed)
    .with_row_index("_idx")
    .with_columns((pl.col("_idx") % clients).alias("_split"))
    .partition_by("_split", include_key=False)
)


splits = [s.drop("_idx") for s in client_splits]

print(splits[0].head)

num_classes = int(df["label"].max()) + 1

global_counts = np.bincount(df["label"].to_numpy(), minlength=num_classes)
P_global = global_counts / global_counts.sum()

jsd_train = []
tvd_train = []
client_N = []
for i, split in enumerate(splits):
    client_counts = np.bincount(split["label"].to_numpy(), minlength=num_classes)
    P_client = client_counts / client_counts.sum()

    jsd = jensenshannon(P_client, P_global, base=2) ** 2
    tvd = 0.5 * np.abs(P_client - P_global).sum()

    jsd_train.append(jsd)
    tvd_train.append(tvd)
    
    print(f"Client {i} -> JSD: {jsd:.6f}, TVD: {tvd:.6f}")





embedding_now = False
skew_now = True

if embedding_now:
    for i in range(clients):
        labels = splits[i]["label"].to_numpy()
        embeddings = EmbedDNA(splits[i]["sequence"], batch_size=32)
    
        np.savez(
            f"clientinfo\\embeddings_for_client_{i}.npz",
            embeddings=embeddings,
            labels=labels,
            clientID=i,
        )

if skew_now:
    for i in range(clients):
        labels = splits[i]["label"].to_numpy()
        distribution, counts = CalculateLabelNumbers(splits[i])

        np.savez(
            f"clientinfo\\metrics_for_client_{i}.npz",
            distribution=distribution,
            counts=counts,
            clientID=i,
            jsd=jsd_train[i],
            tvd=tvd_train[i],
        )