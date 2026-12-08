A reimplementation of Parametric Feature Transfer: One-shot Federated Learning with Foundation Models on a Covid Variant Dataset


Used mini-batching on my RTX 4070 (12GB)


To Run:
uv run client_embedding (This is to make the embeddings for the clients, makes embeddings and GMM files)
uv run test_embedding (Embeedded testing data)
uv run server or uv run K_sweep

It makes a clientinfo directory to put the k_sweep results and client files
Needs the data (train.csv , test.csv) in Dataset/covid_variants


Limitations:
Low ceiling, The oracle baseline only hit a 52% accuracy with mean pooling. It likely loses some of the nuance in the mutations
Requires a high K to achieve a close result. Which could result in a breakdown of performance if certain mutations are rare in a lab.
Only tested 1 seed, and a fixed client class subset.
No privacy testing .


Global Class Counts & Label Distribution
Total samples: 64168
  Class 0:  7700 (0.1200)
  Class 1:  7700 (0.1200)
  Class 2:  7700 (0.1200)
  Class 3:  7700 (0.1200)
  Class 4:  7700 (0.1200)
  Class 5:  4870 (0.0759)
  Class 6:  7700 (0.1200)
  Class 7:  5398 (0.0841)
  Class 8:  7700 (0.1200)


Per-Client Class Counts, Label Distributions & Skew
Client 0 (N=10202) -> JSD: 0.271069, TVD: 0.444115
  Counts: [0:1925, 1:2567, 2:2567, 3:0, 4:0, 5:1218, 6:1925, 7:0, 8:0]
  Dist:   [0:0.189, 1:0.252, 2:0.252, 3:0.000, 4:0.000, 5:0.119, 6:0.189, 7:0.000, 8:0.000]
Client 1 (N=13410) -> JSD: 0.280233, TVD: 0.444115
  Counts: [0:0, 1:0, 2:2567, 3:0, 4:3850, 5:1218, 6:1925, 7:0, 8:3850]
  Dist:   [0:0.000, 1:0.000, 2:0.191, 3:0.000, 4:0.287, 5:0.091, 6:0.144, 7:0.000, 8:0.287]
Client 2 (N=15533) -> JSD: 0.191037, TVD: 0.315890
  Counts: [0:1925, 1:2567, 2:0, 3:2567, 4:3850, 5:0, 6:1925, 7:2699, 8:0]
  Dist:   [0:0.124, 1:0.165, 2:0.000, 3:0.165, 4:0.248, 5:0.000, 6:0.124, 7:0.174, 8:0.000]
Client 3 (N=16749) -> JSD: 0.144555, TVD: 0.253359
  Counts: [0:1925, 1:0, 2:2566, 3:2567, 4:0, 5:1217, 6:1925, 7:2699, 8:3850]
  Dist:   [0:0.115, 1:0.000, 2:0.153, 3:0.153, 4:0.000, 5:0.073, 6:0.115, 7:0.161, 8:0.230]
Client 4 (N=8274) -> JSD: 0.366383, TVD: 0.564113
  Counts: [0:1925, 1:2566, 2:0, 3:2566, 4:0, 5:1217, 6:0, 7:0, 8:0]
  Dist:   [0:0.233, 1:0.310, 2:0.000, 3:0.310, 4:0.000, 5:0.147, 6:0.000, 7:0.000, 8:0.000]

Mean JSD: 0.250655, Mean TVD: 0.404318

K Sweep
┌────────┬──────┬──────────┬──────────┬────────────┬─────────────┐
│ method ┆ K    ┆ accuracy ┆ macro_f1 ┆ comm_mb    ┆ gmm_fit_sec │
│ str    ┆ i64  ┆ f64      ┆ f64      ┆ f64        ┆ f64         │
╞════════╪══════╪══════════╪══════════╪════════════╪═════════════╡
│ Oracle ┆ null ┆ 0.520017 ┆ 0.524826 ┆ 187.992188 ┆ 0.0         │
│ FedPFT ┆ 1    ┆ 0.144322 ┆ 0.121421 ┆ 0.158306   ┆ 1.29        │
│ FedPFT ┆ 2    ┆ 0.146213 ┆ 0.130293 ┆ 0.316612   ┆ 4.46        │
│ FedPFT ┆ 5    ┆ 0.151813 ┆ 0.14314  ┆ 0.791531   ┆ 8.15        │
│ FedPFT ┆ 10   ┆ 0.18632  ┆ 0.180773 ┆ 1.583061   ┆ 12.89       │
│ FedPFT ┆ 20   ┆ 0.271154 ┆ 0.268902 ┆ 3.166122   ┆ 9.92        │
│ FedPFT ┆ 50   ┆ 0.408276 ┆ 0.403817 ┆ 7.915306   ┆ 15.16       │
│ FedPFT ┆ 100  ┆ 0.478674 ┆ 0.478112 ┆ 15.830612  ┆ 27.59       │
│ FedPFT ┆ 200  ┆ 0.501182 ┆ 0.503289 ┆ 31.661224  ┆ 44.86       │
└────────┴──────┴──────────┴──────────┴────────────┴─────────────┘