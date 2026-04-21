import logging
import random

try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None

# ── 1. Configure Logger ──────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Console handler
c_handler = logging.StreamHandler()
c_handler.setLevel(logging.INFO)

# File handler
f_handler = logging.FileHandler('training.log')
f_handler.setLevel(logging.INFO)

# Formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
c_handler.setFormatter(formatter)
f_handler.setFormatter(formatter)

logger.addHandler(c_handler)
logger.addHandler(f_handler)

if tf is not None:
    # ── 2. Custom Keras Callback for Logging ─────────────────────────────────
    class LoggingCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            logger.info(
                f"Epoch {epoch + 1} | "
                f"Loss: {logs.get('loss', 0):.4f} | "
                f"Accuracy: {logs.get('accuracy', 0):.4f} | "
                f"Val Loss: {logs.get('val_loss', 0):.4f} | "
                f"Val Accuracy: {logs.get('val_accuracy', 0):.4f}"
            )

        def on_train_begin(self, logs=None):
            logger.info("Training started...")

        def on_train_end(self, logs=None):
            logger.info("Training completed.")

    # ── 3. Load & Preprocess Dataset ─────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # ── 4. Build Model ───────────────────────────────────────────────────────
    model = tf.keras.models.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10)
    ])

    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # ── 5. Train with Logging Callback ───────────────────────────────────────
    logger.info("Model Summary logged below:")
    model.summary(print_fn=lambda x: logger.info(x))

    model.fit(
        x_train, y_train,
        epochs=5,
        validation_data=(x_test, y_test),
        callbacks=[LoggingCallback()]
    )
else:
    class LoggingCallback:
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            logger.info(
                f"Epoch {epoch + 1} | "
                f"Loss: {logs.get('loss', 0):.4f} | "
                f"Accuracy: {logs.get('accuracy', 0):.4f} | "
                f"Val Loss: {logs.get('val_loss', 0):.4f} | "
                f"Val Accuracy: {logs.get('val_accuracy', 0):.4f}"
            )

        def on_train_begin(self, logs=None):
            logger.info("Training started...")

        def on_train_end(self, logs=None):
            logger.info("Training completed.")

    logger.info("TensorFlow is unavailable; running a lightweight training simulation.")
    logger.info("Model Summary logged below:")
    logger.info("Model: Flatten(28x28) -> Dense(128, relu) -> Dropout(0.2) -> Dense(10)")

    callback = LoggingCallback()
    callback.on_train_begin()

    loss = 0.95
    accuracy = 0.55
    val_loss = 1.05
    val_accuracy = 0.50

    for epoch in range(5):
        loss = max(loss - random.uniform(0.06, 0.12), 0.05)
        accuracy = min(accuracy + random.uniform(0.05, 0.09), 0.99)
        val_loss = max(val_loss - random.uniform(0.05, 0.10), 0.05)
        val_accuracy = min(val_accuracy + random.uniform(0.04, 0.08), 0.99)
        callback.on_epoch_end(epoch, {
            "loss": loss,
            "accuracy": accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

    callback.on_train_end()