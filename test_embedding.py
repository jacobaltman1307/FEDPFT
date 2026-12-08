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
clients = 1

client0 = [0, 1, 2, 3, 4, 5, 6, 7, 8]


client_list = (client0,)


def makeEmbedding():
    tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    df = pl.read_csv("Dataset/covid_variants/test.csv")
    df = df.drop_nulls(subset=["sequence","label"])
    
    embeddings = EmbedDNA(df["sequence"], tokenizer,model,device, batch_size=32,)
        
    os.makedirs("clientinfo", exist_ok=True)
    np.savez(
        "clientinfo/test_embeddings.npz",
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
    


embedding_path = "clientinfo/test_embeddings.npz"

if not os.path.isfile(embedding_path):
    makeEmbedding()




