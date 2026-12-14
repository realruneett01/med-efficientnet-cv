import tensorflow as tf

print("TF Version:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
print("GPUs detected:", gpus)
print("Built with CUDA:", tf.test.is_built_with_cuda())

import subprocess, sys
result = subprocess.run([sys.executable, "-m", "pip", "show", "tensorflow"], capture_output=True, text=True)
print(result.stdout)

try:
    import kagglehub
    print("kagglehub version:", kagglehub.__version__)
except ImportError:
    print("kagglehub NOT installed")

# Check kaggle credentials
import os
kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
print("kaggle.json exists:", os.path.exists(kaggle_json))

# Check if dataset already cached
home = os.path.expanduser("~")
cache_path = os.path.join(home, ".cache", "kagglehub", "competitions", "rsna-2024-lumbar-spine-degenerative-classification")
print("Dataset cached at:", cache_path)
print("Cache exists:", os.path.exists(cache_path))
if os.path.exists(cache_path):
    for root, dirs, files in os.walk(cache_path):
        for f in files[:5]:
            print("  ->", os.path.join(root, f))
        break
