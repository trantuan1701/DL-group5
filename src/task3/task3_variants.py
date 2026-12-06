from tensorflow.keras import Model, layers, ops


MODEL = "cnn_transformer"
VARIANT = "deep_cnn"

if MODEL not in ("cnn_lstm", "cnn_gru", "cnn_bilstm", "cnn_lstm_attention", "cnn_transformer"):
    raise ValueError(f"Sai tên họ mô hình: {MODEL}")

if VARIANT not in (
    "base",
    "deep_cnn",
    "bilstm_encoder",
    "wide_features",
    "additive_attention",
    "multihead_attention",
):
    raise ValueError(f"Sai tên variant: {VARIANT}")

HIDDEN_SIZE = 64
MAX_LEN = 7
VOCAB_SIZE = 13


image = layers.Input((64, 128, 3), name="image")
previous_tokens = layers.Input((MAX_LEN,), dtype="int32", name="decoder_input")


features = layers.Conv2D(32, 3, padding="same", activation="relu")(image)
features = layers.MaxPooling2D(2)(features)

features = layers.Conv2D(64, 3, padding="same", activation="relu")(features)
features = layers.MaxPooling2D(2)(features)

features = layers.Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(features)

if VARIANT == "deep_cnn":
    features = layers.Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(features)

if MODEL == "cnn_transformer" and VARIANT == "wide_features":
    features = layers.MaxPooling2D((2, 1))(features)
else:
    features = layers.MaxPooling2D(2)(features)

features = layers.AveragePooling2D((8, 1))(features)
image_width = features.shape[2]
image_features = layers.Reshape(
    (image_width, HIDDEN_SIZE), name="horizontal_features"
)(features)


if MODEL == "cnn_transformer":
    image_positions = ops.cumsum(
        ops.ones_like(image_features[:, :, 0], dtype="int32"), axis=1
    ) - 1
    image_position_embedding = layers.Embedding(image_width, HIDDEN_SIZE)(image_positions)
    image_features = layers.Add()([image_features, image_position_embedding])

    image_attention = layers.MultiHeadAttention(num_heads=4, key_dim=16)(
        image_features, image_features
    )
    image_features = layers.Add()([image_features, image_attention])
    image_features = layers.LayerNormalization()(image_features)

    image_projection = layers.Dense(128, activation="relu")(image_features)
    image_projection = layers.Dense(HIDDEN_SIZE)(image_projection)
    image_features = layers.Add()([image_features, image_projection])
    image_features = layers.LayerNormalization()(image_features)

    token_features = layers.Embedding(
        VOCAB_SIZE, HIDDEN_SIZE, name="token_embedding"
    )(previous_tokens)
    token_positions = ops.cumsum(
        ops.ones_like(token_features[:, :, 0], dtype="int32"), axis=1
    ) - 1
    token_position_embedding = layers.Embedding(MAX_LEN, HIDDEN_SIZE)(token_positions)
    token_features = layers.Add()([token_features, token_position_embedding])

    token_attention = layers.MultiHeadAttention(num_heads=4, key_dim=16)(
        token_features, token_features, use_causal_mask=True
    )
    token_features = layers.Add()([token_features, token_attention])
    token_features = layers.LayerNormalization()(token_features)

    image_context = layers.MultiHeadAttention(num_heads=4, key_dim=16)(
        token_features, image_features
    )
    token_features = layers.Add()([token_features, image_context])
    token_features = layers.LayerNormalization()(token_features)

    token_projection = layers.Dense(128, activation="relu")(token_features)
    token_projection = layers.Dense(HIDDEN_SIZE)(token_projection)
    token_features = layers.Add()([token_features, token_projection])
    decoded = layers.LayerNormalization()(token_features)

else:
    if MODEL == "cnn_bilstm" or VARIANT == "bilstm_encoder":
        image_features = layers.Bidirectional(
            layers.LSTM(32, return_sequences=True), name="bilstm_encoder"
        )(image_features)

    image_summary = layers.GlobalAveragePooling1D()(image_features)
    state_h = layers.Dense(HIDDEN_SIZE, activation="tanh", name="state_h")(image_summary)
    state_c = layers.Dense(HIDDEN_SIZE, activation="tanh", name="state_c")(image_summary)
    token_features = layers.Embedding(
        VOCAB_SIZE, 32, name="token_embedding"
    )(previous_tokens)

    if MODEL == "cnn_gru":
        decoded = layers.GRU(
            HIDDEN_SIZE, return_sequences=True, name="gru_decoder"
        )(token_features, initial_state=[state_h])
    else:
        decoded = layers.LSTM(
            HIDDEN_SIZE, return_sequences=True, name="lstm_decoder"
        )(token_features, initial_state=[state_h, state_c])

    image_context = None

    if VARIANT == "additive_attention":
        image_context = layers.AdditiveAttention(name="additive_attention")(
            [decoded, image_features]
        )
    elif VARIANT == "multihead_attention":
        image_context = layers.MultiHeadAttention(
            num_heads=4, key_dim=16, name="multihead_attention"
        )(decoded, image_features)
    elif MODEL == "cnn_lstm_attention":
        image_context = layers.Attention(name="attention")([decoded, image_features])

    if image_context is not None:
        decoded = layers.Concatenate(name="decoder_context")([decoded, image_context])


token_scores = layers.Dense(VOCAB_SIZE, name="token_logits")(decoded)
model = Model([image, previous_tokens], token_scores, name=f"{MODEL}_{VARIANT}")

model.summary()
print("Họ mô hình:", MODEL)
print("Variant:", VARIANT)
print("Số vị trí ngang của ảnh:", image_width)
print(f"Số tham số: {model.count_params():,}")
