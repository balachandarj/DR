"""
DenseNet201 transfer-learning model for 5-class DR severity classification.
Architecture faithfully reproduces the paper with one fix: categorical_crossentropy.
Total trainable params (frozen backbone): 17,285  (head only)
Total params: 18,339,269
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet201

NUM_CLASSES   = 5
INPUT_SHAPE   = (224, 224, 3)
DROPOUT_RATE  = 0.5
LEARNING_RATE = 1e-4


def build_model(
    input_shape: tuple = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
    trainable_backbone: bool = False,
) -> tf.keras.Model:
    base = DenseNet201(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base.trainable = trainable_backbone

    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs, training=False)         # keep BN layers in inference mode
    x = layers.GlobalAveragePooling2D()(x)   # (None, 1920)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="DR_DenseNet201")
    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", multi_label=False),
        ],
    )
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
    total = m.count_params()
    print(f"\nTotal params: {total:,}")
    assert total == 18_339_269, f"Unexpected param count: {total:,}"
    print("Param count matches paper. ✓")
