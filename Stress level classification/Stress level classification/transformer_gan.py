import numpy as np
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras import layers
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization, Input, Concatenate, LSTM


# Transformer block for conditional generator
def transformer_block(inputs, head_size, num_heads, ff_dim, dropout=0):
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs  # Residual connection

    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    return x + res  # Residual connection


# Define the generator with reshaped noise input
def build_generator(latent_dim, input_shape):
    real_data_input = Input(shape=input_shape)
    noise_input = Input(shape=(latent_dim,))

    # Reshape noise to match time dimension of real_data_input
    noise_dense = layers.Dense(input_shape[0], activation="relu")(noise_input)
    noise_reshaped = layers.Reshape((input_shape[0], 1))(noise_dense)

    # Concatenate along the time dimension
    x = layers.Concatenate()([real_data_input, noise_reshaped])
    x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(np.prod(input_shape), activation="tanh")(x)
    outputs = layers.Reshape(input_shape)(x)
    return Model([real_data_input, noise_input], outputs)


# Discriminator to classify real vs. generated samples
def build_discriminator(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(32, kernel_size=3, activation="relu")(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(64, kernel_size=3, activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Flatten()(x)
    x = Dense(32, activation="relu")(x)
    outputs = Dense(1, activation="sigmoid")(x)
    return Model(inputs, outputs)


def train_gan(generator, discriminator, gan, X_train, latent_dim, epochs, batch_size=32):
    for epoch in range(epochs):
        # Select a random batch of real data
        idx = np.random.randint(0, X_train.shape[0], batch_size)
        real_data = X_train[idx]
        real_labels = np.ones((batch_size, 1))

        # Generate synthetic data
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        synthetic_data = generator.predict([real_data, noise])
        fake_labels = np.zeros((batch_size, 1))

        # Train discriminator
        d_loss_real = discriminator.train_on_batch(real_data, real_labels)
        d_loss_fake = discriminator.train_on_batch(synthetic_data, fake_labels)

        # Train generator via GAN model
        g_loss = gan.train_on_batch([real_data, noise], real_labels)

        # Optionally, print the progress
        print(
            f"Epoch {epoch + 1}/{epochs} | D Loss Real: {d_loss_real[0]} | D Loss Fake: {d_loss_fake[0]} | G Loss: {g_loss}")

# Generate synthetic data using the trained generator
def generate_synthetic_data(generator, num_samples, latent_dim, real_data):
    noise = np.random.normal(0, 1, (num_samples, latent_dim))
    synthetic_data = generator.predict([real_data, noise])
    return synthetic_data


