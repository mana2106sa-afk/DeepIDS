"""
DeepIDS Reference Implementation (Python / TensorFlow / Keras + imbalanced-learn)
Architecture: SMOTE-ENN -> Sequence Windows -> Bidirectional LSTM + Bahdanau Attention -> Focal Loss
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from imblearn.combine import SMOTEENN


class BahdanauAttention(layers.Layer):
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units, activation="tanh")
        self.v = layers.Dense(1, use_bias=False)

    def call(self, hidden_states):
        score = self.v(self.W(hidden_states))
        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(weights * hidden_states, axis=1)
        return context, tf.squeeze(weights, axis=-1)


def binary_focal_loss(gamma: float = 2.0, alpha: float = 0.75):
    def loss_fn(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        y_true = tf.cast(y_true, tf.float32)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return tf.reduce_mean(-alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt))

    return loss_fn


def build_bilstm_attention_model(
    window_size: int,
    num_features: int,
    hidden_units: int = 12,
    learning_rate: float = 0.012,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> Model:
    inputs = layers.Input(shape=(window_size, num_features), name="flow_sequence")
    bi_lstm = layers.Bidirectional(
        layers.LSTM(hidden_units, return_sequences=True),
        name="bilstm_encoder",
    )(inputs)
    context, _ = BahdanauAttention(hidden_units, name="bahdanau_attention")(bi_lstm)
    outputs = layers.Dense(1, activation="sigmoid", name="intrusion_head")(context)

    model = Model(inputs=inputs, outputs=outputs, name="DeepIDS_BiLSTM_Attention")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=binary_focal_loss(gamma=gamma, alpha=alpha),
        metrics=["accuracy"],
    )
    return model


def apply_smote_enn(X_train: np.ndarray, y_train: np.ndarray):
    sampler = SMOTEENN(random_state=42)
    return sampler.fit_resample(X_train, y_train)
