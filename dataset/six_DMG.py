import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from dataset import *
from dataset.dataset_generator import HARDataGenerator


class SixDMG(HARDataGenerator):
    def __init__(self):
        super(SixDMG, self).__init__()
        self.datapath = r"C:\Users\78289\Downloads\6DMG_mat_061411"
        self.sampling_rate = 60  # Adjust according to actual sampling rate
        self.WINDOW_LENGTH = 36
        self.STRIDE = self.WINDOW_LENGTH // 2

        # Read and process all data
        all_data, all_labels = self._read_all_mat_files()

        # Split dataset (70% training, 15% validation, 15% testing)
        X_train, X_temp, y_train, y_temp = train_test_split(
            all_data, all_labels,
            test_size=0.3,
            # stratify=all_labels,  # Remove this line
            random_state=42
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            # stratify=y_temp,  # Remove this line
            random_state=42
        )
        self.train_data = X_train
        self.train_label = y_train
        self.val_data = X_val
        self.val_label = y_val
        self.test_data = X_test
        self.test_label = y_test

    def _read_all_mat_files(self):
        all_windows = []
        all_labels = []

        for hand in ['matR', 'matL']:
            folder_path = os.path.join(self.datapath, hand)

            for filename in os.listdir(folder_path):
                if filename.endswith('.mat'):
                    gesture_id = int(filename.split('_')[0][1:])
                    mat_path = os.path.join(folder_path, filename)
                    mat_data = loadmat(mat_path)
                    gest_data = mat_data['gest'][8:14].T
                    # print(f"File: {filename}, Data shape: {gest_data.shape}, Label: {gesture_id}")

            for filename in os.listdir(folder_path):
                if filename.endswith('.mat'):
                    # Parse gesture label (00-19 -> 0-19)
                    gesture_id = int(filename.split('_')[0][1:])

                    # Read MAT file
                    mat_path = os.path.join(folder_path, filename)
                    mat_data = loadmat(mat_path)

                    # Extract accelerometer and gyroscope data (6 channels)
                    gest_data = mat_data['gest'][8:14].T  # Shape becomes (n,6)

                    # Split time series into windows
                    windows, labels = self.split_windows(gest_data, gesture_id)
                    if windows is not None:
                        all_windows.append(windows)
                        all_labels.append(labels)

        return np.concatenate(all_windows), np.concatenate(all_labels)

    def split_windows(self, raw_data, label):
        windows = []
        n_samples = len(raw_data)

        # Sliding window segmentation
        for start in range(0, n_samples - self.WINDOW_LENGTH + 1, self.STRIDE):
            end = start + self.WINDOW_LENGTH
            window = raw_data[start:end].T  # Convert to (6, 128) shape
            windows.append(window)

        if not windows:
            return None, None

        return np.stack(windows), np.full(len(windows), label)


if __name__ == "__main__":
    dataset = SixDMG()
    dataset.dataset_verbose()

