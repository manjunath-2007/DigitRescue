"""Export float32 CPU models for a low-memory web worker."""
from pathlib import Path

import numpy as np
import tensorflow as tf


def export(source: Path):
    model = tf.keras.models.load_model(source, compile=False)
    # Fixed dimensions allow the converter to resolve the upsampling shapes.
    @tf.function(input_signature=[tf.TensorSpec([1, 28, 28, 1], tf.float32)])
    def infer(x):
        return model(x, training=False)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([infer.get_concrete_function()])
    content = converter.convert()
    runtime = tf.lite.Interpreter(model_content=content)
    runtime.allocate_tensors()
    for x in np.random.default_rng(12).random((5, 1, 28, 28, 1), dtype=np.float32):
        runtime.set_tensor(runtime.get_input_details()[0]["index"], x)
        runtime.invoke()
        y = runtime.get_tensor(runtime.get_output_details()[0]["index"])
        np.testing.assert_allclose(y, infer(x).numpy(), atol=1e-4, rtol=1e-4)
    source.with_suffix(".tflite").write_bytes(content)


if __name__ == "__main__":
    for name in ("cnn", "autoencoder"):
        export(Path("models") / f"digitrescue_{name}.keras")
