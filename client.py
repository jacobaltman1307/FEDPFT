import sklearn as sk
import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
import torch
from sklearn.mixture import GaussianMixture as GMM

# Things we gotta do
# Get skew
# Guassian Mixutres for the server

seed = 159
clients = 5




def loadClientEmbedding(cid: int):
    data = np.load(f"clientinfo/client_{cid}_embeddings.npz")
    embeddings=data["embeddings"]
    labels=data["labels"]
    return embeddings, labels



def mixGuassians(cid: int, K: int, embeddings: np.ndarray, labels: np.ndarray, seed: int = seed):
    gmms = {}
    for l in np.unique(labels):
        conditional_features = embeddings[labels == l]
        gmm = GMM(n_components=K, covariance_type="diag", random_state=seed)

        gmm.fit(conditional_features)
        gmms[int(l)] = (gmm, conditional_features.shape[0])
    return gmms


def saveGaussians(gmms: dict, cid: int, K: int | None = None):
    classes = sorted(gmms.keys())
    suffix = f"_k{K}" if K is not None else ""
    out_path = f"clientinfo/client_{cid}{suffix}_gaussians.npz"

    np.savez(
        out_path,
        classes=np.array(classes),
        weights=np.stack([gmms[c][0].weights_.astype(np.float32) for c in classes]),
        means=np.stack([gmms[c][0].means_.astype(np.float32) for c in classes]),
        covariances=np.stack([gmms[c][0].covariances_.astype(np.float32) for c in classes]),
        n_samples=np.array([gmms[c][1] for c in classes]),
        clientID=cid,
    )
    return out_path


def fitAllClients(K: int, num_clients: int = clients, seed: int = seed):
    paths = []
    for cid in range(num_clients):
        embeddings, labels = loadClientEmbedding(cid)
        gmms = mixGuassians(cid, K, embeddings, labels, seed=seed)
        paths.append(saveGaussians(gmms, cid, K=K))
    return paths


if __name__ == "__main__":
    fitAllClients(K=50)