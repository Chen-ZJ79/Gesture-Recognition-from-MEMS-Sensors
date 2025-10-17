# DS-SCAN: Dual-Sensor Self-Supervised Contrastive Attention Network

A PyTorch implementation of DS-SCAN, a novel approach for Human Activity Recognition (HAR) that combines self-supervised contrastive learning with multi-head attention mechanisms for dual-sensor (accelerometer and gyroscope) data.

## 🚀 Overview

DS-SCAN is designed to improve human activity recognition by leveraging:
- **Self-supervised contrastive learning** for better feature representation
- **Multi-head attention mechanisms** for sensor fusion
- **Dual-sensor processing** (accelerometer + gyroscope)
- **Enhanced similarity matrices** combining cross-modal and same-modal similarities

## 📊 Supported Datasets

| Dataset | Description | Sensors | Activities | Sampling Rate |
|---------|-------------|---------|------------|---------------|
| **DMG6** | 6DMG Gesture Dataset | Accel + Gyro | 20 gestures | 60 Hz |
| **MGD** | MGD Dataset | Accel + Gyro | Multiple | Variable |
| **UCI_HAR** | UCI Human Activity Recognition | Accel + Gyro | 6 activities | 50 Hz |
| **PAMAP2** | PAMAP2 Physical Activity Monitoring | Multiple | 18 activities | 100 Hz |

### Dataset Downloads

- **6DMG**: [https://mingyu623.github.io/6DMG.html](https://mingyu623.github.io/6DMG.html)
- **MGD**: [https://github.com/xwyangjshb/Fisher-Discriminant-LSTM](https://github.com/xwyangjshb/Fisher-Discriminant-LSTM)
- **UCI-HAR**: [https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- **PAMAP2**: [https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)

## 📁 Project Structure

```
DS-SCAN/
├── models/                          # Model implementations
│   ├── DS_SCAN.py                   # Main DS-SCAN model with attention
│   ├── DS_SCAN_contrastive.py       # DS-SCAN with enhanced contrastive learning
│   ├── DS_SCAN_attentonly.py        # DS-SCAN with attention only
│   ├── Baseline_CNN.py              # Baseline CNN model
│   ├── LSTM.py                      # Classic LSTM model
│   ├── DeepConvLSTM.py              # Deep Convolutional LSTM
│   ├── LSTM_CNN.py                  # LSTM-CNN hybrid
│   ├── CAGE.py                      # CAGE model
│   └── ConvAE.py                    # Convolutional Autoencoder
├── dataset/                         # Dataset handling
│   ├── HAR_dataset.py               # Main dataset class
│   ├── MGD.py                       # MGD dataset
│   ├── six_DMG.py                   # 6DMG dataset
│   ├── uci_har.py                   # UCI HAR dataset
│   └── pamap2.py                    # PAMAP2 dataset
├── utils/                           # Utility functions
│   └── logger.py                    # Logging utilities
├── save/                            # Model checkpoints and results
├── train_DS_SCAN.py                 # Training script for main DS-SCAN
├── train_DS_SCAN_contrastive.py     # Training script for contrastive DS-SCAN
├── train_DS_SCAN_attentonly.py      # Training script for attention-only DS-SCAN
├── train_CAGE.py                     # Training script for CAGE model
├── train_baseline.py                 # Training script for baseline models
├── train_CAE.py                      # Training script for ConvAE
├── create_dataset.py                 # Dataset creation utilities
├── configs.py                       # Configuration parameters
└── README.md                         # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.7+
- PyTorch 1.8+
- CUDA (optional, for GPU acceleration)

### Dependencies

```bash
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn
pip install matplotlib seaborn
pip install tqdm tensorboard
```

## 🎯 Quick Start

### 1. Prepare Dataset

First, organize your dataset in the following structure:
```
data/
├── splits/
│   ├── train_X_36.npy
│   ├── train_Y_36.npy
│   ├── val_X_36.npy
│   ├── val_Y_36.npy
│   ├── test_X_36.npy
│   └── test_Y_36.npy
```

### 2. Train DS-SCAN Model

```bash
# Train main DS-SCAN model
python train_DS_SCAN.py --dataset DMG6 --epochs 200 --batch_size 128

# Train contrastive DS-SCAN model
python train_DS_SCAN_contrastive.py --dataset DMG6 --epochs 200 --lambda_ssl 1.0 --lambda_cls 1.0

# Train attention-only DS-SCAN model
python train_DS_SCAN_attentonly.py --dataset DMG6 --epochs 200 --num_heads 4
```

### 3. Train Baseline Models

```bash
# Train baseline CNN
python train_baseline.py --model BaselineCNN --dataset DMG6

# Train LSTM
python train_baseline.py --model LSTM --dataset DMG6

# Train DeepConvLSTM
python train_baseline.py --model DeepConvLSTM --dataset DMG6
```

## ⚙️ Configuration

### Key Parameters

| Parameter | Description | Default | Options |
|-----------|-------------|---------|---------|
| `--dataset` | Dataset to use | `DMG6` | `MGD`, `DMG6`, `UCI_HAR`, `PAMAP2`, etc. |
| `--model` | Model architecture | `DeepConvLSTM` | `LSTM`, `BaselineCNN`, `DeepConvLSTM`, `LSTMConvNet` |
| `--epochs` | Training epochs | `200` | Any positive integer |
| `--batch_size` | Batch size | `128` | Any positive integer |
| `--learning_rate` | Learning rate | `0.001` | Float value |
| `--lambda_ssl` | SSL loss weight | `1.0` | Float value |
| `--lambda_cls` | Classification loss weight | `1.0` | Float value |
| `--proj_dim` | Projection dimension | `64` | Integer value |
| `--num_heads` | Attention heads | `4` | Integer value |
| `--window_width` | Window size | `0` (auto) | Integer value |
| `--normalize` | Normalize data | `False` | Flag |
| `--pretrain` | Pretraining mode | `False` | Flag |

### Dataset Configuration

Update the dataset paths in `dataset/HAR_dataset.py`:

```python
if dataset == 'DMG6':
    self.ROOT_PATH = r"path/to/your/6DMG_dataset"
    self.sampling_rate = 60
    self.n_actions = 20
    self.window_width = 36
```

## 🧠 Model Architectures

### DS-SCAN Models

1. **DS_SCAN**: Main model with multi-head attention and improved contrastive loss
2. **DS_SCAN_contrastive**: Enhanced version with improved contrastive loss
3. **DS_SCAN_attentonly**: Attention-only version without contrastive learning

### Key Features

- **Dual-sensor processing**: Separate encoders for accelerometer and gyroscope data
- **Multi-head attention**: Fuses features from both sensors
- **Contrastive learning**: Self-supervised learning with similarity matrices
- **Temperature scaling**: Learnable temperature parameter for contrastive loss

### Baseline Models

- **BaselineCNN**: Simple CNN architecture
- **LSTM**: Classic LSTM model
- **DeepConvLSTM**: Deep convolutional LSTM
- **LSTMConvNet**: Hybrid LSTM-CNN architecture

## 📈 Training and Evaluation

### Training Process

1. **Data Loading**: Loads sensor data with specified window size
2. **Feature Extraction**: Dual encoders process accelerometer and gyroscope data
3. **Attention Fusion**: Multi-head attention combines features
4. **Contrastive Learning**: Self-supervised learning with similarity matrices
5. **Classification**: Supervised classification with cross-entropy loss

### Evaluation Metrics

- **Accuracy**: Classification accuracy percentage
- **F1-Score**: Weighted F1-score
- **Confusion Matrix**: Detailed classification results
- **SSL Similarity**: Positive/negative similarity statistics

### Visualization

The training scripts automatically generate:
- **Training curves**: Loss and accuracy over epochs
- **Feature visualizations**: 2D PCA plots of SSL features
- **Similarity matrices**: Cross-modal and same-modal similarities
- **TensorBoard logs**: Detailed training metrics

## 🔧 Advanced Usage

### Custom Dataset

To add a new dataset:

1. Create dataset class in `dataset/` directory
2. Add dataset configuration in `HAR_dataset.py`
3. Update `configs.py` with new dataset option

### Model Customization

To modify model architecture:

1. Edit model files in `models/` directory
2. Adjust hyperparameters in `configs.py`
3. Update training scripts if needed

### Hyperparameter Tuning

Key hyperparameters to tune:
- `--lambda_ssl`: Balance between SSL and classification loss
- `--proj_dim`: Dimension of projection space
- `--num_heads`: Number of attention heads
- `--learning_rate`: Learning rate for optimization
- `--window_width`: Temporal window size

## 📝 Results

The models automatically save:
- **Best model**: `best.pth` (highest validation F1-score)
- **Final model**: `final.pth` (after all epochs)
- **Training logs**: `train.log`
- **Results**: `result` file with metrics
- **Visualizations**: Feature plots and similarity matrices

## 🙏 Acknowledgments

This work is mainly based on the following research:

**Reference Paper**: [Contrastive Accelerometer-Gyroscope Embedding Model for Human Activity Recognition](https://github.com/quotation2520/CAGE4HAR)

**Authors**: Inyong Koo, Yeonju Park, Minki Jeong, Changick Kim

**Code Reference**: [CAGE4HAR](https://github.com/quotation2520/CAGE4HAR)