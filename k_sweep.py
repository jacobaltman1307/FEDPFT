import os
import time
import numpy as np
import polars as pl
import torch

from client import fitAllClients, clients, seed
from server import loadEmbeddings, sampleGmms, trainClassifier, evaluateClassifier

K_VALUES = [1, 2, 5, 10, 20, 50, 100, 200]
EPOCHS = 40


def gmm_comm_cost_mb(num_clients: int, K: int) -> float:
    total_bytes = 0
    for cid in range(num_clients):
        data = np.load(f"clientinfo/client_{cid}_k{K}_gaussians.npz")
        total_bytes += data["weights"].nbytes + data["means"].nbytes + data["covariances"].nbytes
    return total_bytes / (1024 ** 2)


def run_k_sweep(k_values=K_VALUES, epochs: int = EPOCHS):
    test_X, test_y = loadEmbeddings("clientinfo/test_embeddings.npz")
    raw_X, raw_y = loadEmbeddings("clientinfo/all_embeddings.npz")
    raw_comm_mb = raw_X.nbytes / (1024 ** 2)

    print("=== Oracle (Raw Embeddings) ===")
    torch.manual_seed(seed)
    oracle_net = trainClassifier(raw_X, raw_y, epochs=epochs, save_path="classifier_oracle.pt")
    _, oracle_acc, oracle_f1 = evaluateClassifier(oracle_net, test_X, test_y)
    print(f"Oracle -> Acc: {oracle_acc:.4f} | Macro F1: {oracle_f1:.4f} | Comm: {raw_comm_mb:.2f} MB\n")

    rows = [
        {
            "method": "Oracle",
            "K": None,
            "accuracy": float(oracle_acc),
            "macro_f1": float(oracle_f1),
            "comm_mb": float(raw_comm_mb),
            "gmm_fit_sec": 0.0,
        }
    ]

    for K in k_values:
        print(f"=== FedPFT (K={K}) ===")
        gmm_files = [f"clientinfo/client_{cid}_k{K}_gaussians.npz" for cid in range(clients)]

        t0 = time.perf_counter()
        if all(os.path.isfile(p) for p in gmm_files):
            print(f"Using cached GMMs for K={K}")
            fit_sec = 0.0
        else:
            fitAllClients(K=K, num_clients=clients, seed=seed)
            fit_sec = time.perf_counter() - t0
            print(f"Fitted GMMs for K={K} in {fit_sec:.1f}s")

        comm_mb = gmm_comm_cost_mb(clients, K)
        synth_X, synth_y = sampleGmms(clients, seed=seed, K=K)

        torch.manual_seed(seed)
        net = trainClassifier(synth_X, synth_y, epochs=epochs, save_path=f"classifier_fedpft_k{K}.pt")
        _, acc, f1 = evaluateClassifier(net, test_X, test_y)
        print(f"K={K:3d} -> Acc: {acc:.4f} | Macro F1: {f1:.4f} | Comm: {comm_mb:.2f} MB\n")

        rows.append(
            {
                "method": "FedPFT",
                "K": K,
                "accuracy": float(acc),
                "macro_f1": float(f1),
                "comm_mb": float(comm_mb),
                "gmm_fit_sec": round(fit_sec, 2),
            }
        )

    results_df = pl.DataFrame(rows)
    results_df.write_csv("clientinfo/k_sweep_results.csv")
    print("=== K-Sweep Summary ===")
    print(results_df)
    print("\nSaved to clientinfo/k_sweep_results.csv")


if __name__ == "__main__":
    run_k_sweep()
