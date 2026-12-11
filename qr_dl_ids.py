import os
import random

SEED = int(os.environ.get("QRIDS_SEED", 42))
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gc
import json
import time
import hashlib
import logging
import platform
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import sklearn
import imblearn

from collections import Counter
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score,
                             matthews_corrcoef, f1_score, accuracy_score,
                             roc_curve, precision_recall_curve,
                             precision_recall_fscore_support)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from tensorflow.keras.utils import to_categorical

tf.keras.backend.set_floatx("float32")
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("float32")

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception as e:
    print("   op determinism not available:", e)

print("=" * 65)
print("  QUANTUM-RESILIENT DL-IDS  ")
print("=" * 65)
print(f"  TF  : {tf.__version__}")
print(f"  GPUs: {len(tf.config.list_physical_devices('GPU'))}")
print("=" * 65)


class CFG:
    DATA_PATH   = os.environ.get(
        "QRIDS_DATA",
        "/kaggle/input/datasets/primus11/cic-ids-2018-dataset/cic.csv")
    OUT_DIR     = os.environ.get("QRIDS_OUT", "results")
    CHUNK_SIZE  = 250_000
    MAX_ROWS    = 300_000
    RANDOM_SEED = SEED
    TEST_SIZE   = 0.15
    VAL_SIZE    = 0.10
    N_FOLDS     = 5
    BATCH_SIZE  = 4096
    EPOCHS      = 80
    PATIENCE    = 12
    LR          = 3e-4
    LR_MIN      = 1e-6
    QUANTUM_DIM = 32
    LABEL_COL   = "Label"
    DROP_COLS   = ["Timestamp", "Flow ID", "Src IP", "Dst IP", "Src Port"]
    SMOTE_MAX   = 50_000


for sub_dir in ("figures", "logs", "tables", "model"):
    os.makedirs(os.path.join(CFG.OUT_DIR, sub_dir), exist_ok=True)


def out(*parts):
    return os.path.join(CFG.OUT_DIR, *parts)


print("\n[1/8] Loading data …")
t0 = time.time()
chunks, rows = [], 0
try:
    for chunk in pd.read_csv(CFG.DATA_PATH, chunksize=CFG.CHUNK_SIZE,
                             low_memory=False, on_bad_lines="skip"):
        chunk.columns = chunk.columns.str.strip()
        chunks.append(chunk)
        rows += len(chunk)
        print(f"   {rows:,} rows …", end="\r")
        if rows >= CFG.MAX_ROWS:
            break
    df = pd.concat(chunks, ignore_index=True).iloc[:CFG.MAX_ROWS]
    del chunks
    gc.collect()
except FileNotFoundError:
    raise SystemExit(f"Dataset not found at {CFG.DATA_PATH}. "
                     "Download it as described in data/README.md "
                     "or set QRIDS_DATA.")

print(f"\n   ✓ {len(df):,} rows × {df.shape[1]} cols  [{time.time()-t0:.1f}s]")

print("\n[2/8] Preprocessing …")
df.drop(columns=[c for c in CFG.DROP_COLS if c in df.columns],
        inplace=True, errors="ignore")
df[CFG.LABEL_COL] = df[CFG.LABEL_COL].astype(str).str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)

for col in df.select_dtypes(include=[np.number]).columns:
    p1, p99 = df[col].quantile(0.01), df[col].quantile(0.99)
    df[col] = df[col].clip(p1, p99).fillna(df[col].median())

le          = LabelEncoder()
y_all       = le.fit_transform(df[CFG.LABEL_COL])
class_names = le.classes_
n_classes   = len(class_names)

X_num         = df.drop(columns=[CFG.LABEL_COL]).select_dtypes(include=[np.number])
feature_names = X_num.columns.tolist()
X_all         = X_num.values.astype(np.float32)
del df, X_num
gc.collect()

print(f"   Classes ({n_classes}): {list(class_names)}")
print(f"   Features: {X_all.shape[1]}   Samples: {X_all.shape[0]:,}")

fig, ax = plt.subplots(figsize=(10, 4))
uniq, cnts = np.unique(y_all, return_counts=True)
ax.bar([class_names[i] for i in uniq], cnts,
       color=plt.cm.tab10.colors[:len(uniq)])
ax.set_title("Class Distribution", fontweight="bold")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(out("figures", "class_dist.png"), dpi=300,
            bbox_inches="tight", facecolor="white")
plt.close()

print("\n[3/8] Scaling + Quantum Encoding …")
scaler   = MinMaxScaler()
X_scaled = scaler.fit_transform(X_all).astype(np.float32)
del X_all
gc.collect()


def quantum_angle_encode(X, dim=CFG.QUANTUM_DIM, seed=42):
    rng  = np.random.RandomState(seed)
    W    = rng.randn(X.shape[1], dim).astype(np.float32)
    W   /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
    proj = np.pi * X @ W
    return np.concatenate([np.cos(proj),
                           np.sin(proj)], axis=1).astype(np.float32)


Z_parts = [quantum_angle_encode(X_scaled[i:i + 50_000])
           for i in range(0, len(X_scaled), 50_000)]
X_quantum = np.concatenate(Z_parts, axis=0)
del Z_parts
gc.collect()

X_final = np.concatenate([X_scaled, X_quantum], axis=1).astype(np.float32)
del X_scaled, X_quantum
gc.collect()

assert not np.isnan(X_final).any(), "NaN in features!"
print(f"   Feature dim : {X_final.shape[1]}")
print(f"   Value range : [{X_final.min():.3f}, {X_final.max():.3f}]  ✓ NaN-safe")

print("\n[4/8] Mutual Information …")
n_orig  = len(feature_names)
rng_mi  = np.random.RandomState(CFG.RANDOM_SEED)
idx_sub = rng_mi.choice(len(X_final), min(30_000, len(X_final)), replace=False)
mi      = mutual_info_classif(X_final[idx_sub, :n_orig], y_all[idx_sub],
                              random_state=CFG.RANDOM_SEED)
top_k   = min(25, n_orig)
top_idx = np.argsort(mi)[::-1][:top_k]

plt.figure(figsize=(11, 5))
plt.barh([feature_names[i] for i in top_idx][::-1],
         mi[top_idx][::-1], color="steelblue")
plt.title(f"Top-{top_k} Features — Mutual Information", fontweight="bold")
plt.tight_layout()
plt.savefig(out("figures", "feature_importance.png"), dpi=300,
            bbox_inches="tight", facecolor="white")
plt.close()
print(f"   Top: '{feature_names[top_idx[0]]}'  MI={mi[top_idx[0]]:.4f}")

print("\n[5/8] Split + SMOTE …")
X_tv, X_test, y_tv, y_test = train_test_split(
    X_final, y_all,
    test_size=CFG.TEST_SIZE, stratify=y_all,
    random_state=CFG.RANDOM_SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv,
    test_size=CFG.VAL_SIZE / (1 - CFG.TEST_SIZE),
    stratify=y_tv, random_state=CFG.RANDOM_SEED)
del X_final, X_tv, y_tv
gc.collect()

counts  = Counter(y_train)
counts_before_smote = dict(counts)
max_cap = min(CFG.SMOTE_MAX, max(counts.values()))
smote_strategy = {cls: max_cap for cls, cnt in counts.items() if cnt < max_cap}
if smote_strategy:
    k_nn = min(5, min(counts.values()) - 1)
    if k_nn >= 1:
        X_train, y_train = SMOTE(
            sampling_strategy=smote_strategy,
            k_neighbors=k_nn,
            random_state=CFG.RANDOM_SEED
        ).fit_resample(X_train, y_train)
        gc.collect()

SMOTE_TAG = (f"Training after SMOTE (k = {k_nn if smote_strategy else 'n/a'}, "
             f"cap {max_cap:,} per class)")

assert not np.isnan(X_train).any(), "NaN after SMOTE!"
print(f"   {SMOTE_TAG}")
print(f"   Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
print(f"   Class dist: {dict(Counter(y_train))}")

cw      = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
cw_dict = dict(enumerate(cw))

y_train_oh = to_categorical(y_train, n_classes)
y_val_oh   = to_categorical(y_val,   n_classes)
y_test_oh  = to_categorical(y_test,  n_classes)
input_dim  = int(X_train.shape[1])

print(f"\n[6/8] Building model (input_dim={input_dim}) …")


def channel_attention(x, ratio=8):
    dim = int(x.shape[-1])
    se  = layers.GlobalAveragePooling1D()(x)
    se  = layers.Dense(max(dim // ratio, 4), activation="relu")(se)
    se  = layers.Dense(dim, activation="sigmoid")(se)
    se  = layers.Reshape((1, dim))(se)
    return layers.Multiply()([x, se])


def build_model(input_dim, n_classes):
    reg = regularizers.l2(1e-5)
    inp = keras.Input(shape=(input_dim,), name="flow_features", dtype="float32")

    def res_block(x, units, drop=0.25):
        h = layers.Dense(units, kernel_regularizer=reg,
                         kernel_initializer="he_uniform")(x)
        h = layers.LayerNormalization()(h)
        h = layers.Activation("gelu")(h)
        h = layers.Dropout(drop)(h)
        if int(x.shape[-1]) != units:
            x = layers.Dense(units, kernel_regularizer=reg)(x)
        return layers.Add()([x, h])

    mlp = res_block(inp, 512, 0.30)
    mlp = res_block(mlp, 512, 0.30)
    mlp = res_block(mlp, 256, 0.25)
    mlp = res_block(mlp, 128, 0.20)

    cnn = layers.Reshape((input_dim, 1))(inp)
    cnn = layers.Conv1D(64, 7, padding="same", activation="relu",
                        kernel_regularizer=reg)(cnn)
    cnn = layers.BatchNormalization()(cnn)
    cnn = channel_attention(cnn)
    cnn = layers.Conv1D(128, 5, padding="same", activation="relu",
                        kernel_regularizer=reg)(cnn)
    cnn = layers.BatchNormalization()(cnn)
    cnn = channel_attention(cnn)
    cnn = layers.Conv1D(64, 3, padding="same", activation="relu")(cnn)
    cnn = layers.GlobalAveragePooling1D()(cnn)

    G = next((g for g in range(16, 0, -1) if input_dim % g == 0), 1)
    G_size  = input_dim // G
    key_dim = max(G_size // 4, 1)
    attn    = layers.Reshape((G, G_size))(inp)
    attn    = layers.MultiHeadAttention(
                  num_heads=4, key_dim=key_dim, dropout=0.1)(attn, attn)
    attn    = layers.GlobalAveragePooling1D()(attn)
    print(f"   Attention: G={G}, G_size={G_size}, key_dim={key_dim}")

    fused = layers.Concatenate()([mlp, cnn, attn])
    fused = layers.Dense(256, activation="gelu",
                         kernel_regularizer=reg)(fused)
    fused = layers.LayerNormalization()(fused)
    fused = layers.Dropout(0.30)(fused)
    fused = layers.Dense(128, activation="gelu")(fused)
    fused = layers.Dropout(0.20)(fused)
    out_  = layers.Dense(n_classes, activation="softmax",
                         dtype="float32", name="predictions")(fused)

    return keras.Model(inp, out_, name="QR_Attention_IDS")


model = build_model(input_dim, n_classes)
model.summary(line_length=90)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=CFG.LR,
        global_clipnorm=1.0
    ),
    loss="categorical_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]
)


class WarmupLR(callbacks.Callback):
    def __init__(self, warmup_epochs=3, peak_lr=CFG.LR):
        self.warmup  = warmup_epochs
        self.peak_lr = peak_lr

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup:
            new_lr = self.peak_lr * (epoch + 1) / self.warmup
            self.model.optimizer.learning_rate.assign(float(new_lr))


cb_list = [
    callbacks.EarlyStopping(monitor="val_auc", patience=CFG.PATIENCE,
                            restore_best_weights=True, mode="max", verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_auc", factor=0.4, patience=5,
                                min_lr=CFG.LR_MIN, mode="max", verbose=1),
    callbacks.ModelCheckpoint(out("model", "best_qr_ids.keras"),
                              monitor="val_auc", save_best_only=True,
                              mode="max", verbose=0),
    callbacks.CSVLogger(out("logs", "training_log.csv")),
    callbacks.TerminateOnNaN(),
    WarmupLR(warmup_epochs=3),
]

print("\n[7/8] Training …")
t_train = time.time()

history = model.fit(
    X_train, y_train_oh,
    validation_data=(X_val, y_val_oh),
    epochs=CFG.EPOCHS,
    batch_size=CFG.BATCH_SIZE,
    class_weight=cw_dict,
    callbacks=cb_list,
    verbose=1
)
train_time = time.time() - t_train
print(f"\n   ✓ Done in {train_time:.1f}s  ({train_time/60:.1f} min)")

print("\n[8/8] Evaluating …")
y_prob = model.predict(X_test, batch_size=CFG.BATCH_SIZE * 2, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

acc  = accuracy_score(y_test, y_pred)
f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)
f1_m = f1_score(y_test, y_pred, average="macro",    zero_division=0)
mcc  = matthews_corrcoef(y_test, y_pred)
try:
    auc = roc_auc_score(y_test_oh, y_prob, multi_class="ovr", average="macro")
except Exception:
    auc = float("nan")
try:
    ap = average_precision_score(y_test_oh, y_prob, average="macro")
except Exception:
    ap = float("nan")

print("\n" + "=" * 60)
print("  FINAL RESULTS — QR-DL-IDS")
print("=" * 60)
print(f"  Accuracy        : {acc*100:.4f}%")
print(f"  Weighted F1     : {f1_w:.4f}")
print(f"  Macro F1        : {f1_m:.4f}")
print(f"  MCC             : {mcc:.4f}")
print(f"  ROC-AUC (macro) : {auc:.4f}")
print(f"  Avg Precision   : {ap:.4f}")
print(f"  Train Time (s)  : {train_time:.1f}")
print("=" * 60)
print("\nPer-Class Report:")
print(classification_report(y_test, y_pred,
                            target_names=class_names, zero_division=0))

colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
fig    = plt.figure(figsize=(22, 16))
gs     = gridspec.GridSpec(3, 3, hspace=0.5, wspace=0.35)

ax0 = fig.add_subplot(gs[0, 0])
ax0.plot(history.history["loss"],     label="Train")
ax0.plot(history.history["val_loss"], label="Val")
ax0.set_title("Loss", fontweight="bold")
ax0.legend()

ax1 = fig.add_subplot(gs[0, 1])
ax1.plot(history.history["accuracy"],     label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy", fontweight="bold")
ax1.legend()

ax2 = fig.add_subplot(gs[0, 2])
ax2.plot(history.history["auc"],     label="Train")
ax2.plot(history.history["val_auc"], label="Val")
ax2.set_title("AUC", fontweight="bold")
ax2.legend()

ax3 = fig.add_subplot(gs[1, :2])
cm_pct = (confusion_matrix(y_test, y_pred).astype(float)
          / confusion_matrix(y_test, y_pred).sum(axis=1, keepdims=True) * 100)
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            ax=ax3, linewidths=0.5)
ax3.set_title("Confusion Matrix (%)", fontweight="bold")
ax3.set_xlabel("Predicted")
ax3.set_ylabel("Actual")
ax3.tick_params(axis="x", rotation=45)

ax4 = fig.add_subplot(gs[1, 2])
for i, (cn, col) in enumerate(zip(class_names, colors)):
    try:
        fpr, tpr, _ = roc_curve(y_test_oh[:, i], y_prob[:, i])
        a = roc_auc_score(y_test_oh[:, i], y_prob[:, i])
        ax4.plot(fpr, tpr, color=col, lw=1.5, label=f"{cn} ({a:.2f})")
    except Exception:
        pass
ax4.plot([0, 1], [0, 1], "k--", lw=0.8)
ax4.set_title("ROC Curves", fontweight="bold")
ax4.set_xlabel("FPR")
ax4.set_ylabel("TPR")
ax4.legend(fontsize=7, loc="lower right")

ax5 = fig.add_subplot(gs[2, 0])
for i, (cn, col) in enumerate(zip(class_names, colors)):
    try:
        p, r, _ = precision_recall_curve(y_test_oh[:, i], y_prob[:, i])
        ax5.plot(r, p, color=col, lw=1.5, label=cn)
    except Exception:
        pass
ax5.set_title("Precision-Recall", fontweight="bold")
ax5.set_xlabel("Recall")
ax5.set_ylabel("Precision")
ax5.legend(fontsize=7)

ax6 = fig.add_subplot(gs[2, 1])
f1_pc = f1_score(y_test, y_pred, average=None, zero_division=0)
ax6.bar(class_names, f1_pc, color=colors[:len(class_names)])
ax6.set_ylim(0, 1.05)
ax6.tick_params(axis="x", rotation=45)
ax6.set_title("Per-Class F1", fontweight="bold")
for i, v in enumerate(f1_pc):
    ax6.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

ax7 = fig.add_subplot(gs[2, 2])
mnames = ["Accuracy", "Weighted F1", "Macro F1", "MCC(norm)", "ROC-AUC", "Avg Prec"]
mvals  = [acc, f1_w, f1_m, (mcc + 1) / 2,
          auc if not np.isnan(auc) else 0,
          ap if not np.isnan(ap) else 0]
bars = ax7.barh(mnames, mvals,
                color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#00BCD4"])
ax7.set_xlim(0, 1.1)
ax7.set_title("Metric Summary", fontweight="bold")
for bar, v in zip(bars, mvals):
    ax7.text(bar.get_width() + 0.01,
             bar.get_y() + bar.get_height() / 2,
             f"{v:.4f}", va="center", fontsize=9)

fig.suptitle("Quantum-Resilient DL-IDS — CICIDS", fontsize=14, fontweight="bold")
plt.savefig(out("figures", "qr_ids_results.png"), dpi=300,
            bbox_inches="tight", facecolor="white")
plt.close()
print("   ✓ qr_ids_results.png saved")

print("\n[BONUS] 5-Fold Cross Validation …")
X_cv = np.concatenate([X_train, X_val], axis=0)
y_cv = np.concatenate([y_train, y_val], axis=0)
if len(X_cv) > 100_000:
    rng_cv = np.random.RandomState(CFG.RANDOM_SEED)
    idx = rng_cv.choice(len(X_cv), 100_000, replace=False)
    X_cv, y_cv = X_cv[idx], y_cv[idx]


def build_cv_model(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,), dtype="float32")
    x   = layers.Dense(256, activation="gelu")(inp)
    x   = layers.LayerNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation="gelu")(x)
    x   = layers.Dropout(0.2)(x)
    o   = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    m   = keras.Model(inp, o)
    m.compile(
        optimizer=keras.optimizers.Adam(3e-4, global_clipnorm=1.0),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")]
    )
    return m


skf = StratifiedKFold(n_splits=CFG.N_FOLDS, shuffle=True,
                      random_state=CFG.RANDOM_SEED)
cv_acc, cv_auc, cv_f1 = [], [], []

for fold, (tr, vl) in enumerate(skf.split(X_cv, y_cv), 1):
    print(f"   Fold {fold}/{CFG.N_FOLDS} …", end=" ", flush=True)
    Xtr, Xvl = X_cv[tr], X_cv[vl]
    ytr, yvl = y_cv[tr], y_cv[vl]
    m = build_cv_model(input_dim, n_classes)
    m.fit(Xtr, to_categorical(ytr, n_classes),
          validation_data=(Xvl, to_categorical(yvl, n_classes)),
          epochs=25, batch_size=4096,
          callbacks=[
              callbacks.EarlyStopping(monitor="val_auc", patience=5,
                                      restore_best_weights=True, mode="max"),
              callbacks.TerminateOnNaN()
          ],
          verbose=0)
    yp     = np.argmax(m.predict(Xvl, verbose=0), axis=1)
    yprob_ = m.predict(Xvl, verbose=0)
    fa     = accuracy_score(yvl, yp)
    ff     = f1_score(yvl, yp, average="weighted", zero_division=0)
    try:
        fa_auc = roc_auc_score(to_categorical(yvl, n_classes), yprob_,
                               multi_class="ovr", average="macro")
    except Exception:
        fa_auc = float("nan")
    cv_acc.append(fa)
    cv_auc.append(fa_auc)
    cv_f1.append(ff)
    print(f"Acc={fa:.4f}  AUC={fa_auc:.4f}  F1={ff:.4f}")
    del m
    gc.collect()
    tf.keras.backend.clear_session()

print(f"\n   CV Accuracy : {np.mean(cv_acc):.4f} ± {np.std(cv_acc):.4f}")
print(f"   CV AUC      : {np.nanmean(cv_auc):.4f} ± {np.nanstd(cv_auc):.4f}")
print(f"   CV F1       : {np.mean(cv_f1):.4f} ± {np.std(cv_f1):.4f}")

print("\n[FIGS] Generating IEEE-style figures (300 dpi, white background) …")

IEEE_1, IEEE_2 = 3.5, 7.16
plt.rcParams.update({
    "font.family"        : "serif",
    "font.serif"         : ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset"   : "stix",
    "font.size"          : 8,
    "axes.titlesize"     : 8.5,
    "axes.titleweight"   : "bold",
    "axes.labelsize"     : 8,
    "xtick.labelsize"    : 7,
    "ytick.labelsize"    : 7,
    "legend.fontsize"    : 6.5,
    "legend.frameon"     : True,
    "legend.framealpha"  : 0.9,
    "legend.edgecolor"   : "0.7",
    "figure.facecolor"   : "white",
    "axes.facecolor"     : "white",
    "savefig.facecolor"  : "white",
    "savefig.edgecolor"  : "white",
    "axes.linewidth"     : 0.6,
    "axes.grid"          : True,
    "grid.alpha"         : 0.3,
    "grid.linewidth"     : 0.4,
    "lines.linewidth"    : 1.2,
    "xtick.major.width"  : 0.6,
    "ytick.major.width"  : 0.6,
})

PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
       "#E69F00", "#56B4E9", "#F0E442", "#000000"]
CLS_COL = [PAL[i % len(PAL)] for i in range(n_classes)]
short_names = [str(c) for c in class_names]


def save_fig(name):
    plt.savefig(out("figures", name), dpi=300, facecolor="white",
                bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"   ✓ {name}")


H  = history.history
ne = len(H["loss"])
ep = np.arange(1, ne + 1)
be = int(np.argmax(H["val_auc"])) + 1

fig, axs = plt.subplots(2, 2, figsize=(IEEE_2, 5.2))


def _curve(ax, tr, va, ylabel, title):
    ax.plot(ep, tr, color=PAL[0], label="Train")
    ax.plot(ep, va, color=PAL[1], ls="--", label="Validation")
    ax.axvline(be, color="0.4", ls=":", lw=0.9, label=f"Best epoch ({be})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")


_curve(axs[0, 0], H["loss"],     H["val_loss"],     "Categorical cross-entropy", "(a) Loss")
_curve(axs[0, 1], H["accuracy"], H["val_accuracy"], "Accuracy",                  "(b) Accuracy")
_curve(axs[1, 0], H["auc"],      H["val_auc"],      "AUC",                       "(c) AUC")
ax = axs[1, 1]
ax.plot(ep, H["precision"],     color=PAL[0], label="Precision (train)")
ax.plot(ep, H["val_precision"], color=PAL[0], ls="--", label="Precision (val)")
ax.plot(ep, H["recall"],        color=PAL[2], label="Recall (train)")
ax.plot(ep, H["val_recall"],    color=PAL[2], ls="--", label="Recall (val)")
ax.axvline(be, color="0.4", ls=":", lw=0.9)
ax.set_xlabel("Epoch")
ax.set_ylabel("Score")
ax.set_title("(d) Precision & Recall")
ax.legend(loc="lower right")
fig.suptitle(SMOTE_TAG, fontsize=8, y=1.0)
fig.tight_layout()
save_fig("fig1_training_dynamics.png")

cm_raw  = confusion_matrix(y_test, y_pred, labels=np.arange(n_classes))
cm_norm = cm_raw.astype(float) / cm_raw.sum(axis=1, keepdims=True)
fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.3))
sns.heatmap(cm_raw, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=short_names, yticklabels=short_names,
            linewidths=0.5, linecolor="white", ax=axs[0],
            annot_kws={"fontsize": 8})
axs[0].set_title("(a) Confusion matrix (counts)")
sns.heatmap(cm_norm, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1,
            cbar=True, cbar_kws={"shrink": 0.8, "label": "Row-normalised"},
            xticklabels=short_names, yticklabels=short_names,
            linewidths=0.5, linecolor="white", ax=axs[1],
            annot_kws={"fontsize": 8})
axs[1].set_title("(b) Confusion matrix (normalised)")
for a in axs:
    a.set_xlabel("Predicted class")
    a.set_ylabel("True class")
    a.tick_params(axis="x", rotation=30, labelsize=7)
    a.tick_params(axis="y", rotation=0, labelsize=7)
    a.grid(False)
fig.tight_layout()
save_fig("fig2_confusion_matrix.png")

roc_data = {}
for i in range(n_classes):
    try:
        f_, t_, _ = roc_curve(y_test_oh[:, i], y_prob[:, i])
        roc_data[i] = (f_, t_, roc_auc_score(y_test_oh[:, i], y_prob[:, i]))
    except Exception:
        pass
if roc_data:
    all_fpr = np.unique(np.concatenate([v[0] for v in roc_data.values()]))
    mean_tpr = np.mean([np.interp(all_fpr, v[0], v[1]) for v in roc_data.values()], axis=0)
else:
    all_fpr, mean_tpr = np.array([0, 1]), np.array([0, 1])

fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.3))
for k, ax in enumerate(axs):
    for i, (f_, t_, a_) in roc_data.items():
        ax.plot(f_, t_, color=CLS_COL[i], lw=1.2,
                label=f"{short_names[i]} (AUC = {a_:.4f})")
    ax.plot(all_fpr, mean_tpr, color="k", lw=1.5, ls="--",
            label=f"Macro-average (AUC = {auc:.4f})")
    if k == 0:
        ax.plot([0, 1], [0, 1], color="0.5", ls=":", lw=0.8, label="Chance")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title("(a) ROC curves")
        ax.legend(loc="lower right")
    else:
        ax.set_xlim(-0.001, 0.02)
        ax.set_ylim(0.98, 1.001)
        ax.set_title("(b) Zoomed region")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
fig.tight_layout()
save_fig("fig3_roc_curves.png")

fig, ax = plt.subplots(figsize=(IEEE_1, 3.0))
for i in range(n_classes):
    try:
        p_, r_, _ = precision_recall_curve(y_test_oh[:, i], y_prob[:, i])
        ap_i = average_precision_score(y_test_oh[:, i], y_prob[:, i])
        ax.plot(r_, p_, color=CLS_COL[i], label=f"{short_names[i]} (AP = {ap_i:.4f})")
    except Exception:
        pass
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision–Recall curves")
ax.legend(loc="lower left")
fig.tight_layout()
save_fig("fig4_precision_recall.png")

pr_, rc_, f1_, sup_ = precision_recall_fscore_support(
    y_test, y_pred, labels=np.arange(n_classes), zero_division=0)
fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.2),
                        gridspec_kw={"width_ratios": [2.2, 1]})
xx, w = np.arange(n_classes), 0.26
for j, (vals, nm, c) in enumerate([(pr_, "Precision", PAL[0]),
                                   (rc_, "Recall",    PAL[2]),
                                   (f1_, "F1-score",  PAL[1])]):
    bars = axs[0].bar(xx + (j - 1) * w, vals, w, label=nm, color=c,
                      edgecolor="k", linewidth=0.4)
    for b, v in zip(bars, vals):
        axs[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=5.5, rotation=90)
axs[0].set_xticks(xx)
axs[0].set_xticklabels(short_names, rotation=20)
axs[0].set_ylim(0, 1.22)
axs[0].set_ylabel("Score")
axs[0].set_title("(a) Per-class metrics")
axs[0].legend(loc="upper center", ncol=3)
axs[1].bar(xx, sup_, color=CLS_COL, edgecolor="k", linewidth=0.4)
axs[1].set_yscale("log")
axs[1].set_ylim(1, max(sup_) * 6)
for x_, v in zip(xx, sup_):
    axs[1].text(x_, v * 1.15, f"{int(v):,}", ha="center", va="bottom", fontsize=6)
axs[1].set_xticks(xx)
axs[1].set_xticklabels(short_names, rotation=30)
axs[1].set_ylabel("Test samples (log scale)")
axs[1].set_title("(b) Support")
fig.tight_layout()
save_fig("fig5_perclass_metrics.png")

fig, axs = plt.subplots(1, 3, figsize=(IEEE_2, 2.8))
folds = np.arange(1, len(cv_acc) + 1)
for ax, vals, nm, c in zip(axs, [cv_acc, cv_auc, cv_f1],
                           ["Accuracy", "ROC-AUC (macro)", "Weighted F1"],
                           [PAL[0], PAL[1], PAL[2]]):
    vals = np.array(vals, dtype=float)
    mu, sd = np.nanmean(vals), np.nanstd(vals)
    ax.bar(folds, vals, color=c, edgecolor="k", linewidth=0.4, width=0.6)
    ax.axhline(mu, color="k", ls="--", lw=1.0, label=f"Mean = {mu:.4f}")
    ax.axhspan(mu - sd, mu + sd, color="0.5", alpha=0.25,
               label=f"±SD = {sd:.4f}")
    lo = np.nanmin(vals) - max(4 * sd, 5e-4)
    ax.set_ylim(max(0, lo), 1.0005)
    ax.set_xticks(folds)
    ax.set_xlabel("Fold")
    ax.set_ylabel(nm)
    ax.set_title(nm)
    ax.legend(loc="lower right", fontsize=5.8)
fig.suptitle(f"{CFG.N_FOLDS}-fold stratified cross-validation (y-axis truncated)",
             fontsize=8, y=1.02)
fig.tight_layout()
save_fig("fig6_crossvalidation.png")

fig, ax = plt.subplots(figsize=(IEEE_1, 5.0))
vals  = mi[top_idx][::-1]
names = [feature_names[i] for i in top_idx][::-1]
cmap  = plt.cm.viridis
norm  = matplotlib.colors.Normalize(vmin=vals.min(), vmax=vals.max())
ax.barh(names, vals, color=cmap(norm(vals)), edgecolor="k", linewidth=0.3)
ax.set_xlabel("Mutual information (nats)")
ax.set_title(f"Top-{top_k} features by mutual information")
ax.tick_params(axis="y", labelsize=6)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.8)
cb.set_label("MI score", fontsize=7)
cb.ax.tick_params(labelsize=6)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig("fig7_feature_importance.png")

m_lab = ["Accuracy", "Weighted F1", "Macro F1", "MCC", "ROC-AUC", "Avg. Prec."]
m_val = [acc, f1_w, f1_m, mcc,
         auc if not np.isnan(auc) else 0.0,
         ap if not np.isnan(ap) else 0.0]
rmin  = max(0.0, np.floor((min(m_val) - 0.01) * 50) / 50)
ang   = np.linspace(0, 2 * np.pi, len(m_val), endpoint=False).tolist()
fig   = plt.figure(figsize=(IEEE_2, 3.4))
axr   = fig.add_subplot(1, 2, 1, polar=True)
axr.plot(ang + ang[:1], m_val + m_val[:1], color=PAL[0], lw=1.5, marker="o", ms=3)
axr.fill(ang + ang[:1], m_val + m_val[:1], color=PAL[0], alpha=0.25)
axr.set_xticks(ang)
axr.set_xticklabels(m_lab, fontsize=7)
axr.set_ylim(rmin, 1.0)
axr.set_yticks(np.linspace(rmin, 1.0, 4))
axr.set_yticklabels([f"{t:.3f}" for t in np.linspace(rmin, 1.0, 4)], fontsize=5.5)
axr.set_title("(a) Radar summary", pad=14)
axb = fig.add_subplot(1, 2, 2)
bc  = [PAL[0], PAL[2], PAL[4], PAL[3], PAL[1], PAL[5]]
bb  = axb.barh(m_lab[::-1], m_val[::-1], color=bc[::-1], edgecolor="k", linewidth=0.4)
for b, v in zip(bb, m_val[::-1]):
    axb.text(min(v + 0.0015, 1.0), b.get_y() + b.get_height() / 2, f"{v:.4f}",
             va="center", fontsize=6.5)
axb.set_xlim(rmin, 1.03)
axb.set_xlabel(f"Score (axis starts at {rmin:.2f})")
axb.set_title("(b) Metric values")
fig.tight_layout()
save_fig("fig8_metric_dashboard.png")

conf    = y_prob.max(axis=1)
correct = (y_pred == y_test)
bins_c  = np.linspace(1.0 / n_classes - 0.02, 1.0, 36)
fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.1))
axs[0].hist(conf[correct], bins=bins_c, color=PAL[2], alpha=0.85,
            label=f"Correct (n = {int(correct.sum()):,})",
            edgecolor="k", linewidth=0.3)
if (~correct).any():
    axs[0].hist(conf[~correct], bins=bins_c, color=PAL[1], alpha=0.85,
                label=f"Misclassified (n = {int((~correct).sum()):,})",
                edgecolor="k", linewidth=0.3)
axs[0].set_yscale("log")
axs[0].set_xlabel("Max softmax confidence")
axs[0].set_ylabel("Count (log scale)")
axs[0].set_title("(a) Confidence: correct vs. wrong")
axs[0].legend(loc="upper left")
for i in range(n_classes):
    sel = (y_test == i)
    if sel.any():
        axs[1].hist(y_prob[sel, i], bins=np.linspace(0, 1, 41), alpha=0.6,
                    color=CLS_COL[i], label=short_names[i],
                    edgecolor="k", linewidth=0.3)
axs[1].set_yscale("log")
axs[1].set_xlabel("Softmax probability of true class")
axs[1].set_ylabel("Count (log scale)")
axs[1].set_title("(b) True-class probability")
axs[1].legend(loc="upper left")
fig.tight_layout()
save_fig("fig9_confidence_analysis.png")

pca = PCA(n_components=2, random_state=CFG.RANDOM_SEED)
Z2  = pca.fit_transform(X_test)
ev  = pca.explained_variance_ratio_ * 100
rs  = np.random.RandomState(CFG.RANDOM_SEED)
sub = rs.choice(len(Z2), min(12_000, len(Z2)), replace=False)
err = np.where(~correct)[0]
fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.3))
for i in range(n_classes):
    s_ = sub[y_test[sub] == i]
    axs[0].scatter(Z2[s_, 0], Z2[s_, 1], s=2, color=CLS_COL[i], alpha=0.5,
                   label=short_names[i], rasterized=True, linewidths=0)
axs[0].set_title("(a) True classes")
axs[0].legend(markerscale=4, loc="best")
axs[1].scatter(Z2[sub, 0], Z2[sub, 1], s=2, color="0.75", alpha=0.5,
               label="Correct", rasterized=True, linewidths=0)
if len(err):
    axs[1].scatter(Z2[err, 0], Z2[err, 1], s=14, color=PAL[1], marker="x",
                   linewidths=0.8, label=f"Misclassified ({len(err)})")
axs[1].set_title("(b) Prediction errors")
axs[1].legend(markerscale=2, loc="best")
for a in axs:
    a.set_xlabel(f"PC1 ({ev[0]:.1f}% var.)")
    a.set_ylabel(f"PC2 ({ev[1]:.1f}% var.)")
fig.tight_layout()
save_fig("fig10_pca_feature_space.png")

nb    = 10
edges = np.linspace(1.0 / n_classes, 1.0, nb + 1)
ece, rel_x, rel_y, rel_n = 0.0, [], [], []
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    if lo_ > edges[0]:
        msk = (conf > lo_) & (conf <= hi_)
    else:
        msk = (conf >= lo_) & (conf <= hi_)
    if msk.sum() > 0:
        a_, c_ = correct[msk].mean(), conf[msk].mean()
        rel_x.append(c_)
        rel_y.append(a_)
        rel_n.append(int(msk.sum()))
        ece += msk.sum() / len(conf) * abs(a_ - c_)
brier = np.mean(np.sum((y_prob - y_test_oh) ** 2, axis=1))
fig, axs = plt.subplots(1, 2, figsize=(IEEE_2, 3.3))
axs[0].plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfect calibration")
axs[0].plot(rel_x, rel_y, color=PAL[0], marker="o", ms=4, label="Model")
for x_, y_, n_ in zip(rel_x, rel_y, rel_n):
    axs[0].annotate(f"n={n_:,}", (x_, y_), textcoords="offset points",
                    xytext=(0, -9), ha="center", fontsize=5.5)
axs[0].set_xlabel("Mean predicted confidence")
axs[0].set_ylabel("Empirical accuracy")
axs[0].set_xlim(0, 1.02)
axs[0].set_ylim(0, 1.05)
axs[0].set_title(f"(a) Top-label (ECE = {ece:.4f}, Brier = {brier:.4f})", fontsize=7.5)
axs[0].legend(loc="upper left")
axs[1].plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfect calibration")
for i in range(n_classes):
    try:
        fp_, mp_ = calibration_curve(y_test_oh[:, i], y_prob[:, i],
                                     n_bins=nb, strategy="uniform")
        axs[1].plot(mp_, fp_, color=CLS_COL[i], marker="o", ms=3.5,
                    label=short_names[i])
    except Exception:
        pass
axs[1].set_xlabel("Mean predicted probability")
axs[1].set_ylabel("Fraction of positives")
axs[1].set_xlim(-0.02, 1.02)
axs[1].set_ylim(-0.02, 1.05)
axs[1].set_title("(b) Per-class (one-vs-rest)")
axs[1].legend(loc="upper left")
fig.tight_layout()
save_fig("fig11_calibration.png")

tab_rows = [
    ("Dataset",                         "CICIDS2018 (first 300,000 flows)"),
    ("Model",                           "QR-Attention-CNN-MLP"),
    ("Trainable parameters",            f"{model.count_params():,}"),
    ("Input dimension",                 f"{input_dim} ({n_orig} raw + {input_dim - n_orig} quantum)"),
    ("Training set",                    SMOTE_TAG),
    ("Train / Val / Test samples",      f"{len(X_train):,} / {len(X_val):,} / {len(X_test):,}"),
    ("Accuracy (%)",                    f"{acc*100:.4f}"),
    ("Weighted F1",                     f"{f1_w:.4f}"),
    ("Macro F1",                        f"{f1_m:.4f}"),
    ("MCC",                             f"{mcc:.4f}"),
    ("ROC-AUC (macro, OvR)",            f"{auc:.4f}"),
    ("Average precision (macro)",       f"{ap:.4f}"),
    (f"{CFG.N_FOLDS}-fold CV accuracy", f"{np.mean(cv_acc):.4f} ± {np.std(cv_acc):.4f}"),
    (f"{CFG.N_FOLDS}-fold CV AUC",      f"{np.nanmean(cv_auc):.4f} ± {np.nanstd(cv_auc):.4f}"),
    (f"{CFG.N_FOLDS}-fold CV F1",       f"{np.mean(cv_f1):.4f} ± {np.std(cv_f1):.4f}"),
    ("Training time (s)",               f"{train_time:.1f}"),
]
cls_rows = [(short_names[i], f"{pr_[i]:.4f}", f"{rc_[i]:.4f}",
             f"{f1_[i]:.4f}", f"{int(sup_[i]):,}") for i in range(n_classes)]

rh  = 0.26
h1  = (len(tab_rows) + 2) * rh
h2  = (len(cls_rows) + 3) * rh
fig = plt.figure(figsize=(IEEE_2, h1 + h2 + 0.5))
gs_ = gridspec.GridSpec(2, 1, height_ratios=[h1, h2], hspace=0.12)


def draw_table(ax, title, header, rows, col_x, ha_list, fs=7.5):
    ax.axis("off")
    ax.grid(False)
    n = len(rows) + 2
    ax.set_xlim(0, 1)
    ax.set_ylim(n + 0.3, 0)
    ax.text(0.5, 0.0, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.hlines(0.9, 0, 1, color="k", lw=1.2)
    for x_, t_, h_ in zip(col_x, header, ha_list):
        ax.text(x_, 1.35, t_, ha=h_, va="center", fontsize=fs, fontweight="bold")
    ax.hlines(1.8, 0, 1, color="k", lw=0.6)
    for r_i, row in enumerate(rows):
        for x_, t_, h_ in zip(col_x, row, ha_list):
            ax.text(x_, 2.35 + r_i, t_, ha=h_, va="center", fontsize=fs)
    ax.hlines(n + 0.05, 0, 1, color="k", lw=1.2)


ax_a = fig.add_subplot(gs_[0])
draw_table(ax_a, "TABLE I.  Overall performance of the proposed QR-DL-IDS",
           ["Metric", "Value"], tab_rows, [0.02, 0.45], ["left", "left"])
ax_b = fig.add_subplot(gs_[1])
draw_table(ax_b, "TABLE II.  Per-class test performance",
           ["Class", "Precision", "Recall", "F1-score", "Support"],
           cls_rows, [0.02, 0.38, 0.55, 0.72, 0.98],
           ["left", "center", "center", "center", "right"])
save_fig("fig12_summary_table.png")

print("\n" + "=" * 65)
print("  JOURNAL-READY SUMMARY")
print("=" * 65)
summary = {
    "Accuracy (%)"      : f"{acc*100:.4f}",
    "Weighted F1"       : f"{f1_w:.4f}",
    "Macro F1"          : f"{f1_m:.4f}",
    "MCC"               : f"{mcc:.4f}",
    "ROC-AUC (macro)"   : f"{auc:.4f}",
    "Avg Precision"     : f"{ap:.4f}",
    "CV Acc (mean±std)" : f"{np.mean(cv_acc):.4f}±{np.std(cv_acc):.4f}",
    "CV AUC (mean±std)" : f"{np.nanmean(cv_auc):.4f}±{np.nanstd(cv_auc):.4f}",
    "CV F1  (mean±std)" : f"{np.mean(cv_f1):.4f}±{np.std(cv_f1):.4f}",
    "Train Time (s)"    : f"{train_time:.1f}",
    "Dataset"           : "CICIDS2018",
    "Model"             : "QR-Attention-CNN-MLP",
    "Training Set"      : SMOTE_TAG,
}
for k, v in summary.items():
    print(f"  {k:<24}: {v}")
pd.DataFrame(summary, index=[0]).T.to_csv(
    out("tables", "journal_summary.csv"), header=["Value"])


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def count_row(name, y):
    c = Counter(int(v) for v in y)
    return [name, sum(c.values())] + [c.get(i, 0) for i in range(n_classes)]


before = Counter({int(k): int(v) for k, v in counts_before_smote.items()})
table3 = [
    count_row("Evaluated sample", y_all),
    ["Training (before SMOTE)", sum(before.values())]
    + [before.get(i, 0) for i in range(n_classes)],
    count_row(SMOTE_TAG, y_train),
    count_row("Validation", y_val),
    count_row("Test", y_test),
]
pd.DataFrame(table3, columns=["Partition", "Total"] + list(class_names)).to_csv(
    out("tables", "table3_class_composition.csv"), index=False)

np.savez_compressed(out("predictions.npz"), y_test=y_test, y_pred=y_pred,
                    y_prob=y_prob, class_names=np.array(class_names))

meta = {
    "seed": SEED,
    "smote": SMOTE_TAG,
    "data_file": os.path.basename(CFG.DATA_PATH),
    "data_sha256": sha256(CFG.DATA_PATH),
    "rows_used": int(len(y_all)),
    "raw_features": n_orig,
    "input_dim": input_dim,
    "classes": [str(c) for c in class_names],
    "parameters": int(model.count_params()),
    "python": platform.python_version(),
    "tensorflow": tf.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "imbalanced_learn": imblearn.__version__,
    "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
    "config": {k: v for k, v in vars(CFG).items() if not k.startswith("_")},
    "test_metrics": {
        "accuracy": float(acc),
        "weighted_f1": float(f1_w),
        "macro_f1": float(f1_m),
        "mcc": float(mcc),
        "roc_auc": float(auc),
        "avg_precision": float(ap),
    },
    "cv": {
        "accuracy": [float(v) for v in cv_acc],
        "auc": [float(v) for v in cv_auc],
        "f1": [float(v) for v in cv_f1],
    },
    "train_time_s": float(train_time),
}
with open(out("logs", "run_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2, default=str)

print(f"\n  Outputs written to {CFG.OUT_DIR}/")
print("=" * 65)
print("  DONE ✓")
