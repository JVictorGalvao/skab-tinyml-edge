"""Arquiteturas Conv2D(k, 1) compativeis com CMSIS-NN / pico-tflmicro."""

from tensorflow import keras

layers = keras.layers


def build_teacher_autoencoder(
    input_shape: tuple[int, int, int] = (32, 1, 8),
    name: str = "teacher_conv_ae",
) -> keras.Model:
    """Constroi o Autoencoder Teacher profundo (float32, nuvem).

    Usa Conv2D com kernel (k, 1) e UpSampling2D((2, 1), nearest) para manter
    os mesmos operadores da borda sem usar Conv2DTranspose.
    """
    inputs = keras.Input(shape=input_shape, name="input_window")

    # Encoder: reduz tempo (32 -> 16 -> 8 -> 4) e aumenta canais para extrair padroes.
    x = layers.Conv2D(64, (5, 1), strides=(2, 1), padding="same", activation="relu", name="enc_conv1a")(inputs)
    x = layers.Conv2D(64, (3, 1), strides=(1, 1), padding="same", activation="relu", name="enc_conv1b")(x)
    x = layers.Conv2D(128, (3, 1), strides=(2, 1), padding="same", activation="relu", name="enc_conv2a")(x)
    x = layers.Conv2D(128, (3, 1), strides=(1, 1), padding="same", activation="relu", name="enc_conv2b")(x)

    # Gargalo (bottleneck): comprime a janela para (4, 1, 32).
    x = layers.Conv2D(32, (3, 1), strides=(2, 1), padding="same", activation="relu", name="bottleneck")(x)

    # Decoder: sobe tempo (4 -> 8 -> 16 -> 32) e reconstroi os 8 sensores.
    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up1")(x)
    x = layers.Conv2D(128, (3, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv1a")(x)
    x = layers.Conv2D(128, (3, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv1b")(x)

    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up2")(x)
    x = layers.Conv2D(64, (3, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv2a")(x)
    x = layers.Conv2D(64, (3, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv2b")(x)

    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up3")(x)
    x = layers.Conv2D(64, (5, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv3")(x)

    # Saida linear (activation=None) para reconstruir z-scores positivos e negativos.
    outputs = layers.Conv2D(
        input_shape[-1], (3, 1), strides=(1, 1), padding="same", activation=None, name="dec_out"
    )(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_student_autoencoder(
    input_shape: tuple[int, int, int] = (32, 1, 8),
    filters: tuple[int, ...] = (16, 24, 8, 24, 16),
    name: str = "student_conv_ae",
) -> keras.Model:
    """Constroi o Autoencoder Student compacto com largura configuravel de filtros.

    filters recebe 5 inteiros: (f_enc1, f_enc2, f_bot, f_dec1, f_dec2).
    """
    if len(filters) != 5:
        raise ValueError(f"filters deve conter 5 inteiros, recebido {len(filters)}.")

    filtros_int = []
    for valor in filters:
        n = int(valor)
        if n <= 0:
            raise ValueError(f"Todos os filtros devem ser > 0, recebido {filters}.")
        filtros_int.append(n)

    f_enc1, f_enc2, f_bot, f_dec1, f_dec2 = filtros_int
    inputs = keras.Input(shape=input_shape, name="input_window")

    # Encoder enxuto (1 convolucao por bloco)
    x = layers.Conv2D(f_enc1, (5, 1), strides=(2, 1), padding="same", activation="relu", name="enc_conv1")(inputs)
    x = layers.Conv2D(f_enc2, (3, 1), strides=(2, 1), padding="same", activation="relu", name="enc_conv2")(x)
    x = layers.Conv2D(f_bot, (3, 1), strides=(2, 1), padding="same", activation="relu", name="bottleneck")(x)

    # Decoder enxuto
    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up1")(x)
    x = layers.Conv2D(f_dec1, (3, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv1")(x)

    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up2")(x)
    x = layers.Conv2D(f_dec2, (5, 1), strides=(1, 1), padding="same", activation="relu", name="dec_conv2")(x)

    x = layers.UpSampling2D(size=(2, 1), interpolation="nearest", name="dec_up3")(x)
    outputs = layers.Conv2D(
        input_shape[-1], (3, 1), strides=(1, 1), padding="same", activation=None, name="dec_out"
    )(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=name)
