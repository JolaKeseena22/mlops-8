import time
import random
from prometheus_client import start_http_server, Gauge, Counter, Summary

# ── Define Prometheus Metrics ─────────────────────────────────────────────────
train_loss     = Gauge('ml_train_loss',     'Training loss per epoch')
train_accuracy = Gauge('ml_train_accuracy', 'Training accuracy per epoch')
val_loss       = Gauge('ml_val_loss',       'Validation loss per epoch')
val_accuracy   = Gauge('ml_val_accuracy',   'Validation accuracy per epoch')
epoch_counter  = Counter('ml_epoch_total',  'Total epochs completed')
train_duration = Summary('ml_training_duration_seconds', 'Time per epoch')

def simulate_training(epochs=5):
    """Simulates epoch metrics and exposes them via Prometheus."""
    print("Prometheus metrics server running at http://localhost:8000/metrics")
    
    loss, acc = 0.9, 0.6  # Starting values

    for epoch in range(1, epochs + 1):
        with train_duration.time():
            time.sleep(2)  # Simulate training time

        # Simulate improving metrics
        loss     -= random.uniform(0.05, 0.15)
        acc      += random.uniform(0.03, 0.08)
        v_loss    = loss + random.uniform(0.01, 0.05)
        v_acc     = acc - random.uniform(0.01, 0.03)

        # Update Prometheus gauges
        train_loss.set(round(loss, 4))
        train_accuracy.set(round(acc, 4))
        val_loss.set(round(v_loss, 4))
        val_accuracy.set(round(v_acc, 4))
        epoch_counter.inc()

        print(f"Epoch {epoch} | Loss: {loss:.4f} | Accuracy: {acc:.4f}")

if __name__ == "__main__":
    start_http_server(8000)           # Start Prometheus endpoint
    simulate_training(epochs=5)
    print("Training simulation complete. Metrics still available at :8000")
    while True:
        time.sleep(10)               # Keep server alive