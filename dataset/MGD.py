# import scipy.io as sio
# import numpy as np
# import os
# from sklearn.model_selection import train_test_split
# from dataset.dataset_generator import HARDataGenerator
#
#
# class MGD(HARDataGenerator):
#     def __init__(self, save_path='data/splits'):
#         super(MGD, self).__init__()
#         self.datapath = r"C:\baidunetdiskdownload\database"
#         self.sampling_rate = 200
#         self.WINDOW_LENGTH = 128
#         self.n_actions = 12
#         self.save_path = save_path
#
#         # Create save directory
#         os.makedirs(self.save_path, exist_ok=True)
#
#         # Load and process data
#         data_mat = sio.loadmat(self.datapath)
#         X_train_raw, y_train_raw = self._process_subset(data_mat['data_train'][0], 'train')
#         X_test, y_test = self._process_subset(data_mat['data_test'][0], 'test')
#
#         # Split train/validation sets
#         X_train, X_val, y_train, y_val = train_test_split(
#             X_train_raw, y_train_raw,
#             test_size=0.3,
#             stratify=y_train_raw,
#             random_state=42
#         )
#
#         # Save dataset
#         self._save_dataset(X_train, y_train, 'train')
#         self._save_dataset(X_val, y_val, 'val')
#         self._save_dataset(X_test, y_test, 'test')
#
#         # Load data into memory
#         self._load_dataset()
#
#     def _process_subset(self, data, subset_name):
#         num_samples = len(data)
#         num_time = data[0][0].shape[0]
#
#         X = np.zeros((num_samples, 6, num_time), dtype='float32')
#         y = np.zeros(num_samples, dtype='int32')
#
#         for i in range(num_samples):
#             sample_data = data[i][0]
#             X[i] = sample_data[:, :6].T
#
#             # New label validation
#             raw_label = int(sample_data[0, 6])
#             # if raw_label < 0 or raw_label > 11:
#             #     raise ValueError(f"Invalid label value for {subset_name} sample {i}: {raw_label} (should be 1-12)")
#             y[i] = raw_label
#
#         return X, y
#
#     def _save_dataset(self, data, labels, split):
#         """Save as .npy files"""
#         np.save(os.path.join(self.save_path, f"{split}_X.npy"), data)
#         np.save(os.path.join(self.save_path, f"{split}_Y.npy"), labels)
#
#     def _load_dataset(self):
#         """Load saved data"""
#         self.train_data = np.load(os.path.join(self.save_path, "train_X.npy"))
#         self.train_label = np.load(os.path.join(self.save_path, "train_Y.npy"))
#         self.val_data = np.load(os.path.join(self.save_path, "val_X.npy"))
#         self.val_label = np.load(os.path.join(self.save_path, "val_Y.npy"))
#         self.test_data = np.load(os.path.join(self.save_path, "test_X.npy"))
#         self.test_label = np.load(os.path.join(self.save_path, "test_Y.npy"))
#
#
# if __name__ == "__main__":
#     # Initialize and automatically save dataset
#     dataset = MGD(save_path='data/splits_MGD')
#     dataset.dataset_verbose()
import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from dataset.dataset_generator import HARDataGenerator

class MGD(HARDataGenerator):
    def __init__(self, save_path='data/splits/MGD'):
        super(MGD, self).__init__()
        self.datapath = r"C:\baidunetdiskdownload\database.mat"
        self.sampling_rate = 200  # According to paper description 200Hz
        self.WINDOW_LENGTH = 128  # Align with model input
        self.STRIDE = 64          # 50% overlap rate
        self.n_actions = 12       # 12 gesture categories
        self.save_path = save_path

        # Create save directory
        os.makedirs(self.save_path, exist_ok=True)

        # Main processing pipeline
        all_data, all_labels = self._load_and_segment_data()
        self._split_and_save(all_data, all_labels)
        self._load_dataset()

    def _load_and_segment_data(self):
        """Load original .mat file and perform window segmentation"""
        data_mat = loadmat(self.datapath)
        X_train_raw, y_train_raw = self._process_subset(data_mat['data_train'][0], 'train')
        X_test, y_test = self._process_subset(data_mat['data_test'][0], 'test')
        return np.concatenate([X_train_raw, X_test]), np.concatenate([y_train_raw, y_test])

    def _process_subset(self, data, subset_name):
        """Process single data subset (train/test)"""
        all_windows = []
        all_labels = []

        for i in range(len(data)):
            raw_segment = data[i][0]
            # Extract sensor data (6 channels) and labels
            sensor_data = raw_segment[:, :6]      # Shape (n,6)
            raw_label = int(raw_segment[0, 6])   # Label is in the 7th column of the first time point

            # Window segmentation
            windows = self._split_windows(sensor_data, raw_label)
            if windows is not None:
                all_windows.extend(windows)
                all_labels.extend([raw_label] * len(windows))

        return np.stack(all_windows), np.array(all_labels)

    def _split_windows(self, raw_data, label):
        """Perform sliding window segmentation (core method)"""
        windows = []
        n_samples = raw_data.shape[0]

        # Sliding window cutting (force alignment to 128)
        for start_idx in range(0, n_samples - self.WINDOW_LENGTH + 1, self.STRIDE):
            end_idx = start_idx + self.WINDOW_LENGTH
            window = raw_data[start_idx:end_idx].T  # Transpose to (6, 128)
            assert window.shape == (6, self.WINDOW_LENGTH), f"Window shape error: {window.shape}"
            windows.append(window)

        return np.array(windows) if windows else None

    def _split_and_save(self, all_data, all_labels):
        """Dataset splitting and saving (stratified sampling)"""
        # Stratified splitting (70% training, 15% validation, 15% testing)
        X_train, X_temp, y_train, y_temp = train_test_split(
            all_data, all_labels,
            test_size=0.3,
            stratify=all_labels,
            random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=42
        )

        # Save processed data
        np.save(os.path.join(self.save_path, "train_X.npy"), X_train)
        np.save(os.path.join(self.save_path, "train_Y.npy"), y_train)
        np.save(os.path.join(self.save_path, "val_X.npy"), X_val)
        np.save(os.path.join(self.save_path, "val_Y.npy"), y_val)
        np.save(os.path.join(self.save_path, "test_X.npy"), X_test)
        np.save(os.path.join(self.save_path, "test_Y.npy"), y_test)

    def _load_dataset(self):
        """Load preprocessed dataset"""
        self.train_data = np.load(os.path.join(self.save_path, "train_X.npy"))
        self.train_label = np.load(os.path.join(self.save_path, "train_Y.npy"))
        self.val_data = np.load(os.path.join(self.save_path, "val_X.npy"))
        self.val_label = np.load(os.path.join(self.save_path, "val_Y.npy"))
        self.test_data = np.load(os.path.join(self.save_path, "test_X.npy"))
        self.test_label = np.load(os.path.join(self.save_path, "test_Y.npy"))

    def save_split(self, save_dir):
        """Inherited save method (compatible interface)"""
        pass  # Already saved in __init__

    def dataset_verbose(self):
        """Print dataset statistics"""
        print(f"\n[MGD Dataset]")
        print(f"  Training samples: {len(self.train_data)}")
        print(f"  Validation samples: {len(self.val_data)}")
        print(f"  Test samples: {len(self.test_data)}")
        print(f"  Input shape: (6, {self.WINDOW_LENGTH})")

if __name__ == "__main__":
    dataset = MGD(save_path='data/splits/MGD')
    dataset.dataset_verbose()