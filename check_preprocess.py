import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input

x = np.array([0.0, 128.0, 255.0], dtype=np.float32)
out = preprocess_input(x)
print("Input:", x)
print("Output:", out)
