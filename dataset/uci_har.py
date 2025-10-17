import os
import numpy as np
from dataset import *
from dataset.dataset_generator import HARDataGenerator


class UCI_HAR(HARDataGenerator):
    def __init__(self):
        super(UCI_HAR, self).__init__()
        self.datapath = r"C:\Users\78289\Downloads\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"
        self.sampling_rate = 50
        self.WINDOW_LENGTH = 128
        self.STRIDE = self.WINDOW_LENGTH // 2

        # Read training data
        data, labels, subject = self._read_UCI_HAR("train")
        train_idx = np.where(subject < 28)
        val_idx = np.where(subject >= 28)  # subject 28, 29, 30 used for validation

        self.train_data, self.train_label = self.split_windows(data[train_idx], labels[train_idx])
        self.val_data, self.val_label = self.split_windows(data[val_idx], labels[val_idx])

        # Read test data
        test_data, test_labels, _ = self._read_UCI_HAR("test")
        self.test_data, self.test_label = self.split_windows(test_data, test_labels)

    def _read_UCI_HAR(self, split="train"):
        split_path = os.path.join(self.datapath, split)

        # Get labels
        label_path = os.path.join(split_path, "y_" + split + ".txt")
        labels = np.loadtxt(label_path)
        subject_path = os.path.join(split_path, "subject_" + split + ".txt")
        subject = np.loadtxt(subject_path)

        self.label_map = [
            (1, 'WALKING'),
            (2, 'WALKING_UPSTAIRS'),
            (3, 'WALKING_DOWNSTAIRS'),
            (4, 'SITTING'),
            (5, 'STANDING'),
            (6, 'LAYING'),
        ]

        # Read sensor data
        signal_path = os.path.join(split_path, "Inertial Signals")
        channel_files = os.listdir(signal_path)
        channel_files.sort()
        datalist = []
        for f in channel_files[:6]:  # Only keep body_acc/gyro_x/y/z data
            signal = np.loadtxt(os.path.join(signal_path, f))
            datalist.append(signal)
        data = np.stack(datalist, axis=1)  # shape = (num_samples, num_channels, seq_length)

        return data, labels - 1, subject

    def split_windows(self, data, labels):
        """Split data using sliding window"""
        windowed_data = []
        windowed_labels = []
        sample_index = 0  # Record sample index

        for i in range(0, data.shape[0] - self.WINDOW_LENGTH + 1, self.STRIDE):
            window = data[i:i + self.WINDOW_LENGTH]  # Extract 128-length window
            window_label = np.bincount(labels[i:i + self.WINDOW_LENGTH].astype(int)).argmax()  # Use mode as window label

            windowed_data.append(window)
            windowed_labels.append(window_label)

            # **Print window shape**
            print(f"Sample {sample_index}: shape={window.shape}")
            sample_index += 1

        return np.array(windowed_data), np.array(windowed_labels)


if __name__ == "__main__":
    uci = UCI_HAR()
    uci.dataset_verbose()
