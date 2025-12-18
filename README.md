# FLAD: Federated Anomaly Detection

A comprehensive framework for federated learning-based anomaly detection supporting multiple algorithms, models, and data distribution strategies.

## Overview

This project implements federated learning for anomaly detection across distributed clients with support for:
- Multiple federated learning algorithms (FedAvg, FedProx, SCAFFOLD, MOON)
- Various deep learning-based anomaly detection models
- Flexible data partitioning strategies (IID and Non-IID)
- Comprehensive evaluation metrics and logging

## Features

- **Federated Learning Algorithms**
  - FedAvg (Federated Averaging)
  - FedProx (Federated Proximal)
  - SCAFFOLD (Stochastic Controlled Averaging)
  - MOON (Model-Contrastive Federated Learning)

- **Anomaly Detection Models**
  - DeepSVDD (Deep Support Vector Data Description)
  - RCA (Robust Covariance Anomaly)
  - REPEN (Representation Learning)
  - RDP (Reconstruction with Deep Prior)
  - ICL (Interpretable Contrastive Learning)
  - NeuTraL (Neural Transformation Learning)

- **Data Distribution Strategies**
  - IID (Independent and Identically Distributed)
  - Non-IID with clustered partitioning
  - Dirichlet distribution-based splitting
  - Distance-based partitioning

## Installation

### Prerequisites
```bash
Python 3.10+
CUDA 12.6.0 (for GPU support)
```

### Setup

1. Clone the repository:
```bash
git clone TODO
cd FLAD
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Single Experiment

Run a single federated learning experiment:
```bash
python runner_fedavg.py \
    --dataset 33_skin \
    --FL_algo FedAvg \
    --n_client 5 \
    --n_rounds 150 \
    --client_epochs 5 \
    --alpha 0.7 \
    --learning_rate 1e-5 \
    --non_iid 1 \
    --seed 42
```

### Grid Search on SLURM Cluster

Submit a grid search job:
```bash
sbatch run_all.sh
```

Edit the script to customize parameters:
```bash
# In run_federated_grid.sh
DATASETS=("33_skin" "24_mnist")
FL_ALGOS=("FedAvg" "FedProx")
N_CLIENTS=(5 10 20)
ALPHAS=(0.0001 0.07 0.7 3.0 8.0 1000.0)
```

## Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--seed` | int | 42 | Random seed for reproducibility |
| `--n_client` | int | 5 | Number of federated clients |
| `--n_rounds` | int | 100 | Number of federated learning rounds |
| `--client_epochs` | int | 5 | Local training epochs per client |
| `--alpha` | float | 0.3 | Dirichlet distribution parameter (controls Non-IID degree) |
| `--non_iid` | int | 1 | Data distribution: 0=IID, 1=Non-IID |
| `--dataset` | str | "33_skin" | Dataset name |
| `--learning_rate` | float | 1e-5 | Learning rate for model training |
| `--FL_algo` | str | "FedAvg" | Federated learning algorithm |
| `--fedprox_mu` | float | 0.01 | FedProx proximal term coefficient |
| `--moon_mu` | float | 1.0 | MOON contrastive loss weight |
| `--moon_temperature` | float | 0.5 | MOON temperature parameter |

## Available Datasets

The framework supports 47+ datasets for anomaly detection:
```
10_cover, 11_donors, 12_fault, 13_fraud, 14_glass,
15_Hepatitis, 16_http, 17_InternetAds, 18_Ionosphere, 19_landsat,
1_ALOI, 20_letter, 21_Lymphography, 22_magic.gamma, 23_mammography,
24_mnist, 25_musk, 26_optdigits, 27_PageBlocks, 28_pendigits,
29_Pima, 2_annthyroid, 30_satellite, 31_satimage-2, 32_shuttle,
33_skin, 34_smtp, 35_SpamBase, 36_speech, 37_Stamps,
38_thyroid, 39_vertebral, 3_backdoor, 40_vowels, 41_Waveform,
42_WBC, 43_WDBC, 44_Wilt, 45_wine, 46_WPBC,
47_yeast, 4_breastw, 5_campaign, 6_cardio, 7_Cardiotocography,
8_celeba, 9_census
```

## Project Structure
```
.
├── runner.py                     # Main training script
├── run_federated_grid.sh         # SLURM grid search script
├── aggregation_algo/             # Federated learning algorithms
│   ├── FedAvg.py
│   ├── FedProx.py
│   ├── Scaffold.py
│   └── MOON.py
├── model/                        # Anomaly detection models
│   ├── DeepSVDD.py
│   ├── RCA.py
│   ├── REPEN.py
│   └── ...
├── data/                         # Data loading and partitioning
│   ├── DataGenerator.py
│   └── federated_split_*.py
├── result/                       # Experiment results
│   └── fedavg/
│       ├── iid/
│       └── noniid/
└── logs/                         # Training logs
    └── federated/
```

## Output

Results are saved as CSV files in `./result/fedavg/{iid|noniid}/` with the following columns:

- `dataset`: Dataset name
- `n_clients`: Number of clients
- `client_epochs`: Local training epochs
- `alpha`: Non-IID parameter
- `non_iid`: Distribution type
- `global_f1`: F1 score on test set
- `global_aucroc`: AUC-ROC score
- `global_aucpr`: AUC-PR score
- `JSD`: Jensen-Shannon Divergence (data heterogeneity)
- `MMD`: Maximum Mean Discrepancy
- `HD`: Hellinger Distance
- `Loss`: Final training loss

## Evaluation Metrics

The framework evaluates models using:

- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area Under the Receiver Operating Characteristic curve
- **AUC-PR**: Area Under the Precision-Recall curve
- **Distribution Metrics**: JSD, MMD, HD for measuring data heterogeneity

## Alpha Parameter Guide

The `alpha` parameter controls the degree of Non-IID distribution:

- `alpha = 1000.0`: Nearly IID (homogeneous)
- `alpha = 8.0`: Slightly Non-IID
- `alpha = 3.0`: Moderately Non-IID
- `alpha = 0.7`: Highly Non-IID
- `alpha = 0.0001`: Extremely Non-IID (pathological)

## Citation

If you use this code in your research, please cite:
```bibtex
@article{yourpaper2024,
  title={Federated Learning for Anomaly Detection},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## Contact

For questions or issues, please open an issue on GitHub or contact [zanjieid@gmail.com]

## Acknowledgments

- Federated learning algorithms based on [relevant papers]
- Anomaly detection models adapted from [relevant sources]
- Data partitioning strategies from [relevant references]# FLAD
