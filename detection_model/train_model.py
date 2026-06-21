"""
Train the 1-D CNN acoustic event detector (MB / SW / BG).

Architecture
------------
  Input: raw waveform window  (win_samples,) → reshaped to (win_samples, 1)
  Conv1D(16, 32, stride=4) → BN → ReLU
  Conv1D(32, 16, stride=2) → BN → ReLU
  Conv1D(64,  8, stride=2) → BN → ReLU
  GlobalAveragePooling1D
  Dense(64, relu) → Dropout(0.3)
  Dense(3, softmax)          0=MB  1=SW  2=BG

Outputs (--out_dir)
-------------------
  best_model.keras       Keras SavedModel (best val-F1 checkpoint)
  detector.tflite        Dynamic-range-quantised TFLite binary
  train_history.json     per-epoch loss + metrics
  eval_report.txt        sklearn classification_report on val set
  confusion_matrix.png   normalised confusion matrix

Usage
-----
  # quick smoke-test (200 epochs, small data)
  python train_model.py --data_dir data --epochs 5 --batch_size 128

  # full run with the venv interpreter
  /mnt/hypatia/venv/bin/python train_model.py --data_dir data --epochs 60
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# ── optional import guards ────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    sys.exit("TensorFlow not found.  Activate the project venv:\n"
             "  source /mnt/hypatia/venv/bin/activate")

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    sys.exit("scikit-learn not found.  pip install scikit-learn")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── silence TF INFO/WARNING spam ─────────────────────────────────────────────
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

CLASS_NAMES = ['MB', 'SW', 'BG']
N_CLASSES   = 3


# ─────────────────────────────────────────────────────────────────────────────
# Per-window normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalise_windows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Per-window zero-mean / unit-variance normalisation.

    Matches what the Android app will do after reading the int16 buffer
    (subtract DC offset, scale to unit power).  Applied in-place on a copy.
    """
    X = X.copy()
    mu  = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1,  keepdims=True) + eps
    X   = (X - mu) / std
    return X.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Model definition
# ─────────────────────────────────────────────────────────────────────────────

def build_model(win_samples: int = 960, n_classes: int = N_CLASSES) -> keras.Model:
    """
    Lightweight 1-D CNN.  < 35 k parameters — compatible with TFLite + NNAPI.
    """
    inp = keras.Input(shape=(win_samples, 1), name='waveform')

    x = keras.layers.Conv1D(16, kernel_size=32, strides=4,
                            padding='same', use_bias=False)(inp)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)

    x = keras.layers.Conv1D(32, kernel_size=16, strides=2,
                            padding='same', use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)

    x = keras.layers.Conv1D(64, kernel_size=8, strides=2,
                            padding='same', use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)

    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(64, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(n_classes, activation='softmax', name='class_probs')(x)

    return keras.Model(inp, out, name='AcousticEventDetector')


# ─────────────────────────────────────────────────────────────────────────────
# Macro-F1 metric (mean of per-class F1, excluding BG)
# ─────────────────────────────────────────────────────────────────────────────

class MacroF1(keras.metrics.Metric):
    """Mean F1 over MB and SW classes (ignores BG for the headline metric)."""

    def __init__(self, n_classes=N_CLASSES, name='macro_f1', **kw):
        super().__init__(name=name, **kw)
        self.n_classes = n_classes
        # one scalar variable per class — avoids slice→tensor issue
        self.tp = [self.add_weight(name=f'tp{c}', initializer='zeros')
                   for c in range(n_classes)]
        self.fp = [self.add_weight(name=f'fp{c}', initializer='zeros')
                   for c in range(n_classes)]
        self.fn = [self.add_weight(name=f'fn{c}', initializer='zeros')
                   for c in range(n_classes)]

    def update_state(self, y_true, y_pred, sample_weight=None):
        pred = tf.cast(tf.argmax(y_pred, axis=1), tf.int32)
        true = tf.cast(tf.argmax(y_true, axis=1), tf.int32)
        for c in range(self.n_classes):
            pred_c = tf.equal(pred, c)
            true_c = tf.equal(true, c)
            self.tp[c].assign_add(tf.reduce_sum(tf.cast(pred_c & true_c,  tf.float32)))
            self.fp[c].assign_add(tf.reduce_sum(tf.cast(pred_c & ~true_c, tf.float32)))
            self.fn[c].assign_add(tf.reduce_sum(tf.cast(~pred_c & true_c, tf.float32)))

    def result(self):
        f1s = []
        for c in [0, 1]:   # MB and SW only — BG is support, not the goal
            prec = self.tp[c] / (self.tp[c] + self.fp[c] + 1e-8)
            rec  = self.tp[c] / (self.tp[c] + self.fn[c] + 1e-8)
            f1s.append(2 * prec * rec / (prec + rec + 1e-8))
        return tf.reduce_mean(tf.stack(f1s))

    def reset_state(self):
        for c in range(self.n_classes):
            self.tp[c].assign(0.0)
            self.fp[c].assign(0.0)
            self.fn[c].assign(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _plot_confusion_matrix(cm: np.ndarray, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = range(N_CLASSES)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True',      fontsize=11)
    ax.set_title('Normalised confusion matrix (validation set)', fontsize=11)
    thresh = 0.5
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f'{cm[i, j]:.2f}',
                    ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > thresh else 'black')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_history(history: dict, out_path: str) -> None:
    epochs = range(1, len(history['loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history['loss'],     label='train')
    axes[0].plot(epochs, history['val_loss'], label='val')
    axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    f1_key = [k for k in history if k.startswith('macro_f1') and not k.startswith('val')]
    vf1_key = [k for k in history if k.startswith('val_macro_f1')]
    if f1_key:
        axes[1].plot(epochs, history[f1_key[0]],  label='train F1')
    if vf1_key:
        axes[1].plot(epochs, history[vf1_key[0]], label='val F1')
    axes[1].set_title('Macro-F1 (MB+SW)'); axes[1].set_xlabel('Epoch')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# TFLite conversion
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_tflite(model: keras.Model, out_path: str,
                      X_rep: np.ndarray | None = None) -> None:
    """
    Convert Keras model to TFLite with dynamic-range quantisation.

    If X_rep (representative dataset) is provided, full INT8 quantisation is
    attempted; otherwise dynamic-range (float16-compatible) is used.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if X_rep is not None:
        n_rep = min(200, len(X_rep))
        rep_sample = X_rep[:n_rep].reshape(n_rep, -1, 1).astype(np.float32)

        def representative_dataset():
            for sample in rep_sample:
                yield [sample[np.newaxis, :, :]]

        converter.representative_dataset   = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type  = tf.float32   # keep float I/O for Android
        converter.inference_output_type = tf.float32

    tflite_model = converter.convert()
    with open(out_path, 'wb') as fh:
        fh.write(tflite_model)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"  TFLite saved → {out_path}  ({size_kb:.1f} kB)")


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train(
    data_dir:    str   = 'data',
    out_dir:     str   = 'model',
    val_frac:    float = 0.20,
    epochs:      int   = 60,
    batch_size:  int   = 256,
    lr:          float = 1e-3,
    patience:    int   = 10,
    seed:        int   = 0,
    no_tflite:   bool  = False,
    int8_quant:  bool  = False,
) -> keras.Model:
    os.makedirs(out_dir, exist_ok=True)
    tf.random.set_seed(seed)
    np.random.seed(seed)

    # ── 1. load data ──────────────────────────────────────────────────────────
    print("Loading dataset …")
    X = np.load(os.path.join(data_dir, 'X.npy'))
    y = np.load(os.path.join(data_dir, 'y.npy'))
    info_path = os.path.join(data_dir, 'dataset_info.json')
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        win_samples = info.get('win_samples', X.shape[1])
    else:
        win_samples = X.shape[1]

    N = len(y)
    print(f"  {N:,} windows  |  shape {X.shape}  |  classes "
          + "  ".join(f"{c}:{(y==i).sum():,}" for i, c in enumerate(CLASS_NAMES)))

    # ── 2. normalise ──────────────────────────────────────────────────────────
    print("Normalising windows …")
    X = normalise_windows(X)

    # ── 3. train / val split (stratified) ────────────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_frac, random_state=seed, stratify=y
    )
    print(f"  train: {len(y_tr):,}   val: {len(y_val):,}")

    # add channel dim for Conv1D: (N, win, 1)
    X_tr  = X_tr[:, :, np.newaxis]
    X_val = X_val[:, :, np.newaxis]

    # one-hot
    y_tr_oh  = keras.utils.to_categorical(y_tr,  N_CLASSES)
    y_val_oh = keras.utils.to_categorical(y_val, N_CLASSES)

    # ── 4. class weights ──────────────────────────────────────────────────────
    counts = np.bincount(y_tr, minlength=N_CLASSES).astype(float)
    total  = counts.sum()
    # inverse-frequency weighting, clipped to [0.5, 20]
    raw_w  = total / (N_CLASSES * counts + 1e-8)
    raw_w  = np.clip(raw_w, 0.5, 20.0)
    class_weight = {i: float(raw_w[i]) for i in range(N_CLASSES)}
    print(f"  class weights: "
          + "  ".join(f"{c}={class_weight[i]:.2f}" for i, c in enumerate(CLASS_NAMES)))

    # ── 5. build + compile ────────────────────────────────────────────────────
    model = build_model(win_samples=win_samples)
    model.summary(print_fn=print, expand_nested=False)
    print(f"  Total params: {model.count_params():,}")

    lr_schedule = keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=lr,
        first_decay_steps=max(1, epochs // 3) * (len(y_tr) // batch_size + 1),
        t_mul=1.5, m_mul=0.8,
    )
    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=lr_schedule),
        loss      = 'categorical_crossentropy',
        metrics   = [
            keras.metrics.CategoricalAccuracy(name='acc'),
            MacroF1(name='macro_f1'),
        ],
    )

    # ── 6. callbacks ──────────────────────────────────────────────────────────
    ckpt_path = os.path.join(out_dir, 'best_model.keras')
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath        = ckpt_path,
            monitor         = 'val_macro_f1',
            mode            = 'max',
            save_best_only  = True,
            verbose         = 1,
        ),
        keras.callbacks.EarlyStopping(
            monitor              = 'val_macro_f1',
            mode                 = 'max',
            patience             = patience,
            restore_best_weights = True,
            verbose              = 1,
        ),
        # Note: ReduceLROnPlateau is incompatible with LearningRateSchedule objects.
        # LR is already managed by CosineDecayRestarts on the optimiser.
    ]

    # ── 7. train ──────────────────────────────────────────────────────────────
    print(f"\nTraining for up to {epochs} epochs …")
    t0 = time.time()
    history = model.fit(
        X_tr, y_tr_oh,
        validation_data = (X_val, y_val_oh),
        epochs          = epochs,
        batch_size      = batch_size,
        class_weight    = class_weight,
        callbacks       = callbacks,
        verbose         = 1,
    )
    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed:.1f} s")

    # reload best checkpoint
    if os.path.exists(ckpt_path):
        model = keras.models.load_model(ckpt_path,
                                        custom_objects={'MacroF1': MacroF1})

    # ── 8. evaluation ─────────────────────────────────────────────────────────
    print("\nEvaluating on validation set …")
    y_prob = model.predict(X_val, batch_size=batch_size, verbose=0)
    y_pred = y_prob.argmax(axis=1)

    report = classification_report(y_val, y_pred, target_names=CLASS_NAMES, digits=4)
    print(report)

    cm = confusion_matrix(y_val, y_pred, normalize='true')

    # per-class metrics for JSON
    report_dict = classification_report(
        y_val, y_pred, target_names=CLASS_NAMES, output_dict=True
    )

    # ── 9. save artefacts ─────────────────────────────────────────────────────
    # history
    hist_dict = {k: [float(v) for v in vals]
                 for k, vals in history.history.items()}
    with open(os.path.join(out_dir, 'train_history.json'), 'w') as fh:
        json.dump(hist_dict, fh, indent=2)

    # eval report
    with open(os.path.join(out_dir, 'eval_report.txt'), 'w') as fh:
        fh.write(report)
        fh.write('\nConfusion matrix (normalised):\n')
        fh.write(np.array2string(cm, precision=3))

    # summary JSON
    best_epoch = int(np.argmax(history.history.get('val_macro_f1', [0])))
    summary = {
        'best_epoch':   best_epoch + 1,
        'val_macro_f1': float(max(history.history.get('val_macro_f1', [0]))),
        'val_loss':     float(history.history['val_loss'][best_epoch]),
        'val_acc':      float(history.history['val_acc'][best_epoch]),
        'per_class':    report_dict,
        'train_seconds': elapsed,
        'n_params':     model.count_params(),
    }
    with open(os.path.join(out_dir, 'train_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    # plots
    _plot_confusion_matrix(cm, os.path.join(out_dir, 'confusion_matrix.png'))
    _plot_history(hist_dict,   os.path.join(out_dir, 'training_curves.png'))
    print(f"  Plots saved to {out_dir}/")

    # ── 10. TFLite conversion ─────────────────────────────────────────────────
    if not no_tflite:
        tflite_path = os.path.join(out_dir, 'detector.tflite')
        rep_data = X_val[:500] if int8_quant else None
        convert_to_tflite(model, tflite_path, X_rep=rep_data)

    print(f"\nAll artefacts in {os.path.abspath(out_dir)}/")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(
        description='Train 1-D CNN acoustic event detector',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--data_dir',   default=os.path.join(_HERE, 'data'),
                   help='directory containing X.npy / y.npy / dataset_info.json')
    p.add_argument('--out_dir',    default=os.path.join(_HERE, 'model'))
    p.add_argument('--val_frac',   type=float, default=0.20)
    p.add_argument('--epochs',     type=int,   default=60)
    p.add_argument('--batch_size', type=int,   default=256)
    p.add_argument('--lr',         type=float, default=1e-3,
                   help='initial learning rate (cosine-decay schedule)')
    p.add_argument('--patience',   type=int,   default=10,
                   help='early-stopping patience (epochs)')
    p.add_argument('--seed',       type=int,   default=42)
    p.add_argument('--no_tflite',  action='store_true',
                   help='skip TFLite conversion')
    p.add_argument('--int8',       action='store_true',
                   help='use full INT8 quantisation (requires representative data)')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    train(
        data_dir   = args.data_dir,
        out_dir    = args.out_dir,
        val_frac   = args.val_frac,
        epochs     = args.epochs,
        batch_size = args.batch_size,
        lr         = args.lr,
        patience   = args.patience,
        seed       = args.seed,
        no_tflite  = args.no_tflite,
        int8_quant = args.int8,
    )
