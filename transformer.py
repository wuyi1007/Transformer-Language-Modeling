# transformer.py

import os
import time
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
import matplotlib.pyplot as plt
from typing import List
from utils import *


# Wraps an example: stores the raw input string (input), the indexed form of the string (input_indexed),
# a tensorized version of that (input_tensor), the raw outputs (output; a numpy array) and a tensorized version
# of it (output_tensor).
# Per the task definition, the outputs are 0, 1, or 2 based on whether the character occurs 0, 1, or 2 or more
# times previously in the input sequence (not counting the current occurrence).
class LetterCountingExample(object):
    def __init__(self, input: str, output: np.array, vocab_index: Indexer):
        self.input = input
        self.input_indexed = np.array([vocab_index.index_of(ci) for ci in input])
        self.input_tensor = torch.LongTensor(self.input_indexed)
        self.output = output
        self.output_tensor = torch.LongTensor(self.output)


# Should contain your overall Transformer implementation. You will want to use Transformer layer to implement
# a single layer of the Transformer; this Module will take the raw words as input and do all of the steps necessary
# to return distributions over the labels (0, 1, or 2).
class Transformer(nn.Module):
    def __init__(self, vocab_size, num_positions, d_model, d_internal, num_classes, num_layers, use_alibi=False, alibi_slope=0.1):
        """
        :param vocab_size: vocabulary size of the embedding layer
        :param num_positions: max sequence length that will be fed to the model; should be 20
        :param d_model: see TransformerLayer
        :param d_internal: see TransformerLayer
        :param num_classes: number of classes predicted at the output layer; should be 3
        :param num_layers: number of TransformerLayers to use; can be whatever you want
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        # self.position_embedding = nn.Embedding(num_positions, d_model)
        self.layers = nn.ModuleList([TransformerLayer(d_model, d_internal, use_alibi=use_alibi, alibi_slope=alibi_slope) for _ in range(num_layers)])
        self.output_layer = nn.Linear(d_model, num_classes)
        # Part 1 new: Initialize positional embeddings
        self.position_embedding = PositionalEncoding(d_model=d_model, num_positions=num_positions)

    def forward(self, indices):
        """

        :param indices: list of input indices
        :return: A tuple of the softmax log probabilities (should be a 20x3 matrix) and a list of the attention
        maps you use in your layers (can be variable length, but each should be a 20x20 matrix)
        """
        x = self.embedding(indices)
        # Part 1 new: Add positional embeddings
        x = self.position_embedding(x)
        attention_maps = []
        # Pass the input through each Transformer layer
        for layer in self.layers:
            x, attention = layer(x)
            attention_maps.append(attention)
        output = self.output_layer(x)
        return torch.log_softmax(output, dim=-1), attention_maps


# Your implementation of the Transformer layer goes here. It should take vectors and return the same number of vectors
# of the same length, applying self-attention, the feedforward layer, etc.
class TransformerLayer(nn.Module):
    # Part 1 exploration (2): ALiBi configuration added
    def __init__(self, d_model, d_internal, use_alibi=False, alibi_slope=0.1, causal=False):
        """
        :param d_model: The dimension of the inputs and outputs of the layer (note that the inputs and outputs
        have to be the same size for the residual connection to work)
        :param d_internal: The "internal" dimension used in the self-attention computation. Your keys and queries
        should both be of this length.
        """
        super().__init__()
        self.d_internal = d_internal
        # Part 1 exploration (2): ALiBi configuration
        self.alibi = use_alibi
        self.alibi_slope = alibi_slope

        # Part 2 exploration: uses transformer from part 1
        self.causal = causal

        # Self-attention weights and feedforward layers
        self.w_query = nn.Linear(d_model, d_internal)
        self.w_key = nn.Linear(d_model, d_internal)
        self.w_value = nn.Linear(d_model, d_internal)

        self.w_output = nn.Linear(d_internal, d_model)

        # Residual connection for attention output
        self.linear1 = nn.Linear(d_model, d_internal)
        self.linear2 = nn.Linear(d_internal, d_model)

        # Activation functions and softmax for attention scores
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, input_vecs):
        # Compute queries, keys, and values
        queries = self.w_query(input_vecs)
        keys = self.w_key(input_vecs)
        values = self.w_value(input_vecs)

        # Compute attention scores
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / (self.d_internal ** 0.5)

        # Part 1 exploration (2): Apply ALiBi if enabled
        if self.alibi:
            seq_len = input_vecs.shape[-2]
            positions = torch.arange(seq_len, device=input_vecs.device)
            distances = torch.abs(positions.unsqueeze(1) - positions.unsqueeze(0))
            # Problem found: missing -
            alibi_bias = -distances * self.alibi_slope
            scores = scores + alibi_bias

        # Part 2 exploration: Apply causal mask if enabled
        if self.causal:
            seq_len = input_vecs.shape[-2]
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=input_vecs.device) * float('-inf'), diagonal=1)
            scores = scores + causal_mask
        
        attention_weights = self.softmax(scores)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, values)
        attention_output = self.w_output(attention_output)

        # Apply feedforward layers with residual connection
        ff_output = self.linear2(self.relu(self.linear1(attention_output + input_vecs)))
        output_vecs = input_vecs + ff_output + attention_output

        return output_vecs, attention_weights


# Implementation of positional encoding that you can use in your network
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, num_positions: int=20, batched=False):
        """
        :param d_model: dimensionality of the embedding layer to your model; since the position encodings are being
        added to character encodings, these need to match (and will match the dimension of the subsequent Transformer
        layer inputs/outputs)
        :param num_positions: the number of positions that need to be encoded; the maximum sequence length this
        module will see
        :param batched: True if you are using batching, False otherwise
        """
        super().__init__()
        # Dict size
        self.emb = nn.Embedding(num_positions, d_model)
        self.batched = batched

    def forward(self, x):
        """
        :param x: If using batching, should be [batch size, seq len, embedding dim]. Otherwise, [seq len, embedding dim]
        :return: a tensor of the same size with positional embeddings added in
        """
        # Second-to-last dimension will always be sequence length
        input_size = x.shape[-2]
        indices_to_embed = torch.tensor(np.asarray(range(0, input_size))).type(torch.LongTensor)
        if self.batched:
            # Use unsqueeze to form a [1, seq len, embedding dim] tensor -- broadcasting will ensure that this
            # gets added correctly across the batch
            emb_unsq = self.emb(indices_to_embed).unsqueeze(0)
            return x + emb_unsq
        else:
            return x + self.emb(indices_to_embed)


# This is a skeleton for train_classifier: you can implement this however you want
def train_classifier(args, train, dev):
    # Set up model, optimizer, and loss function
    vocab_size = 27
    num_positions = 20
    d_model = 64
    d_internal = 32
    num_classes = 3
    # Part 1 new: Number of Transformer layers from 1 to 2; 
    # Part 1(a) exploration: from 2 to 4
    # Part 1(b) exploration: ALiBi configuration: #layers = 2
    num_layers = 4

    # Part 1(b) exploration: ALiBi configuration parameters
    use_alibi = False
    alibi_slope = 0.1

    num_epoches = 10
    batch_size = 32
    learning_rate = 1e-3
    torch.manual_seed(0)

    model = Transformer(vocab_size=vocab_size, num_positions=num_positions, d_model=d_model, d_internal=d_internal, num_classes=num_classes, num_layers=num_layers, use_alibi=use_alibi, alibi_slope=alibi_slope)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    loss_function = nn.NLLLoss()

    # Training loop
    for epoch in range(num_epoches):
        model.train()
        loss_this_epoch = 0.0

        random.seed(epoch)
        ex_idxs = [i for i in range(0, len(train))]
        random.shuffle(ex_idxs)

        # Iterate over batches of training examples
        for start in range(0, len(train), batch_size):
            batch_idxs = ex_idxs[start:start+batch_size]

            # Prepare the inputs and targets for this batch
            inputs = torch.stack([train[idx].input_tensor for idx in batch_idxs])
            targets = torch.stack([train[idx].output_tensor for idx in batch_idxs])

            optimizer.zero_grad()
            # Or log_probs, _ = model.forward(inputs)?
            log_probs, _ = model(inputs)
            loss = loss_function(log_probs.reshape(-1, num_classes), targets.reshape(-1))
            loss.backward()
            optimizer.step()
            loss_this_epoch += loss.item() * len(batch_idxs)
        
        average_loss = loss_this_epoch / len(train)
        print(f"Epoch {epoch}: Average Loss = {average_loss}")
        model.eval()

        # Evaluate on the development set
        with torch.no_grad():
            decode(model, dev)
    model.eval()
    return model



####################################
# DO NOT MODIFY IN YOUR SUBMISSION #
####################################
def decode(model: Transformer, dev_examples: List[LetterCountingExample], do_print=False, do_plot_attn=False, do_attention_normalization_test=False):
    """
    Decodes the given dataset, does plotting and printing of examples, and prints the final accuracy.
    :param model: your Transformer that returns log probabilities at each position in the input
    :param dev_examples: the list of LetterCountingExample
    :param do_print: True if you want to print the input/gold/predictions for the examples, false otherwise
    :param do_plot_attn: True if you want to write out plots for each example, false otherwise
    :return:
    """
    num_correct = 0
    num_total = 0
    if len(dev_examples) > 100:
        print("Decoding on a large number of examples (%i); not printing or plotting" % len(dev_examples))
        do_print = False
        do_plot_attn = False
        do_attention_normalization_test = False
    for i in range(0, len(dev_examples)):
        ex = dev_examples[i]
        (log_probs, attn_maps) = model.forward(ex.input_tensor)
        predictions = np.argmax(log_probs.detach().numpy(), axis=1)
        if do_print:
            print("INPUT %i: %s" % (i, ex.input))
            print("GOLD %i: %s" % (i, repr(ex.output.astype(dtype=int))))
            print("PRED %i: %s" % (i, repr(predictions)))
        if do_plot_attn:
            os.makedirs("plots", exist_ok=True)
            for j in range(0, len(attn_maps)):
                attn_map = attn_maps[j]
                fig, ax = plt.subplots()
                im = ax.imshow(attn_map.detach().numpy(), cmap='hot', interpolation='nearest')
                ax.set_xticks(np.arange(len(ex.input)), labels=ex.input)
                ax.set_yticks(np.arange(len(ex.input)), labels=ex.input)
                ax.xaxis.tick_top()
                # plt.show()
                plt.savefig("plots/%i_attns%i.png" % (i, j))
                plt.close(fig)
        if do_attention_normalization_test:
            normalizes = attention_normalization_test(attn_maps)
            print("%s normalization test on attention maps" % ("Passed" if normalizes else "Failed"))
        acc = sum([predictions[i] == ex.output[i] for i in range(0, len(predictions))])
        num_correct += acc
        num_total += len(predictions)
    print("Accuracy: %i / %i = %f" % (num_correct, num_total, float(num_correct) / num_total))


def attention_normalization_test(attn_maps):
    """
    Tests that the attention maps sum to one over rows
    :param attn_maps: the list of attention maps
    :return:
    """
    for attn_map in attn_maps:
        total_prob_over_rows = torch.sum(attn_map, dim=1)
        if torch.any(total_prob_over_rows < 0.99).item() or torch.any(total_prob_over_rows > 1.01).item():
            print("Failed normalization test: probabilities not sum to 1.0 over rows")
            print("Total probability over rows:", total_prob_over_rows)
            return False
    return True
