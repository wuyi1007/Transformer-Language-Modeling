# transformer_lm.py

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time

from transformer import PositionalEncoding, TransformerLayer

class LanguageModel(object):

    def get_next_char_log_probs(self, context) -> np.ndarray:
        """
        Returns a log probability distribution over the next characters given a context.
        The log should be base e

        NOTE: You should make sure you call model.eval() to determinize inference here (turns off dropout
        layers in TransformerEncoder).
        :param context: the string context that the LM conditions on
        :return: A numpy vector log P(y | context) where y ranges over the output vocabulary.
        """
        raise Exception("Only implemented in subclasses")


class UniformLanguageModel(LanguageModel):
    def __init__(self, voc_size):
        self.voc_size = voc_size

    def get_next_char_log_probs(self, context):
        return np.ones([self.voc_size]) * np.log(1.0/self.voc_size)

class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size, num_positions, d_model, d_internal, num_layers, num_heads, use_transformer_layer=False):
        super().__init__()
        # Whether to use the custom Transformer layer from part 1 or the nn.TransformerEncoder
        self.use_transformer_layer = use_transformer_layer
        self.embedding = nn.Embedding(vocab_size, d_model)

        self.positional_embedding = PositionalEncoding(d_model=d_model, num_positions=num_positions)
        self.encoder = None
        if not use_transformer_layer:
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_internal, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            self.encoder = nn.ModuleList([TransformerLayer(d_model, d_internal, causal=True, use_alibi=False) for _ in range(num_layers)])

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, indices):
        # Embed the input indices and add positional encoding
        embeddings = self.embedding(indices)
        embeddings = self.positional_embedding(embeddings)

        encoded = None
        if not self.use_transformer_layer:
            # Create a causal mask to prevent attending to future positions
            seq_length = embeddings.shape[-2]
            mask = torch.triu(torch.ones(seq_length, seq_length, device=embeddings.device) * float('-inf'), diagonal=1)
            # Apply the encoder with the causal mask
            encoded = self.encoder(embeddings, mask=mask)
        else:
            x = embeddings
            attention_maps = []
            for layer in self.encoder:
                x, attention = layer(x)
                attention_maps.append(attention)
            encoded = x

        # Predict the next character
        output = self.output_layer(encoded)
        return torch.log_softmax(output, dim=-1)


class NeuralLanguageModel(LanguageModel):
    def __init__(self, model, vocab_index, chunk_size):
        self.model = model
        self.vocab_index = vocab_index
        self.chunk_size = chunk_size

        model.eval()

    def get_next_char_log_probs(self, context):
        self.model.eval()

        context = " " + context[-(self.chunk_size - 1):]

        # Convert context to indices, and then to a tensor
        indices = torch.tensor([self.vocab_index.index_of(c) for c in context], dtype=torch.long).unsqueeze(0)

        # Forward pass through the model to get log probabilities
        with torch.no_grad():
            log_probs = self.model(indices)

        return log_probs[0, -1, :].cpu().numpy()


def train_lm(args, train_text, dev_text, vocab_index):
    """
    :param args: command-line args, passed through here for your convenience
    :param train_text: train text as a sequence of characters
    :param dev_text: dev text as a sequence of characters
    :param vocab_index: an Indexer of the character vocabulary (27 characters)
    :return: a NeuralLanguageModel instance trained on the given data
    """
    start_time = time.time()

    # Set hyperparameters for the Transformer language model
    vocab_size = 27
    chunk_size = 20
    d_model = 128
    d_internal = 256

    num_positions = chunk_size
    num_layers = 2
    num_heads = 4
    num_epoches = 10
    learning_rate = 1e-3
    batch_size = 64

    # Part 2 exploration
    use_transformer_layer = False

    torch.manual_seed(0)

    # Initialize the Transformer language model, optimizer, and loss function
    model = TransformerLanguageModel(vocab_size=vocab_size, num_positions=num_positions, d_model=d_model, d_internal=d_internal, num_layers=num_layers, num_heads=num_heads, use_transformer_layer=use_transformer_layer)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.NLLLoss()

    # Prepare the training data as input-target pairs
    train_inputs = []
    train_targets = []
    for start in range(0, len(train_text) - chunk_size + 1, chunk_size):
        chunk = train_text[start:start + chunk_size]
        input_chunk = " " + chunk[:-1]
        target_chunk = chunk
        train_inputs.append(torch.tensor([vocab_index.index_of(c) for c in input_chunk], dtype=torch.long))
        train_targets.append(torch.tensor([vocab_index.index_of(c) for c in target_chunk], dtype=torch.long))

    # Convert the lists of tensors into a single tensor for inputs and targets
    train_inputs = torch.stack(train_inputs)
    train_targets = torch.stack(train_targets)

    for epoch in range(num_epoches):
        model.train()
        loss_this_epoch = 0.0

        random.seed(epoch)
        ex_idxs = list(range(len(train_inputs)))
        random.shuffle(ex_idxs)

        for start in range(0, len(train_inputs), batch_size):
            batch_idxs = ex_idxs[start:start + batch_size]
            batch_inputs = train_inputs[batch_idxs]
            batch_targets = train_targets[batch_idxs]

            # Clear the gradients before the backward pass
            optimizer.zero_grad()
            # Forward pass through the model to get log probabilities
            log_probs = model(batch_inputs)
            loss = loss_function(log_probs.reshape(-1, vocab_size), batch_targets.reshape(-1))
            # Backward pass
            loss.backward()
            # Update the model parameters using the optimizer
            optimizer.step()

            loss_this_epoch += loss.item() * len(batch_inputs)

        average_loss = loss_this_epoch / len(train_inputs)

        print(f"Epoch {epoch + 1}, Average Loss: {average_loss:.6f}, Training Perplexity: {np.exp(average_loss):.6f}")

        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Total elapsed time for Epoch {epoch + 1} : {elapsed_time:.2f} seconds")
        if elapsed_time > 500:
            print("Training is taking too long, stopping early.")
            break

    model.eval()
    return NeuralLanguageModel(model, vocab_index, chunk_size)
