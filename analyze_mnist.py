import numpy as np

def analyze_dataset():
    print("Loading MNIST dataset...")
    train_images = np.load('MINST/train_images.npy')
    train_labels = np.load('MINST/train_labels.npy')
    test_images = np.load('MINST/test_images.npy')
    test_labels = np.load('MINST/test_labels.npy')

    print(f"Train Images Shape: {train_images.shape}")
    print(f"Train Images Dtype: {train_images.dtype}")
    print(f"Train Images Min/Max: {train_images.min()} / {train_images.max()}")
    print("-" * 30)
    print(f"Train Labels Shape: {train_labels.shape}")
    print(f"Train Labels Dtype: {train_labels.dtype}")
    print(f"Train Labels Unique Values: {np.unique(train_labels)}")
    print("-" * 30)
    print(f"Test Images Shape: {test_images.shape}")
    print(f"Test Images Dtype: {test_images.dtype}")
    print(f"Test Images Min/Max: {test_images.min()} / {test_images.max()}")
    print("-" * 30)
    print(f"Test Labels Shape: {test_labels.shape}")
    print(f"Test Labels Dtype: {test_labels.dtype}")
    print(f"Test Labels Unique Values: {np.unique(test_labels)}")
    print("-" * 30)

    # Let's inspect the first image textually as an example (sub-sampled to save space if needed, or just print a corner)
    # print("Sample of the first train image (top-left 5x5):")
    # print(train_images[0, :5, :5])

if __name__ == "__main__":
    analyze_dataset()
