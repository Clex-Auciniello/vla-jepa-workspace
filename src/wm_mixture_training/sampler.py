"""Una vera epoca = tutte le finestre, prima di ricominciare.

Il seed iniziale 1000 e' identico su TUTTI i rank. Solo l'ordine delle
finestre cambia a ogni epoca (seed+epoch); ogni rank prende una porzione
disgiunta dello stesso batch globale. Ultimo batch completato con un massimo
di global_batch-1 finestre ripetute, ma soltanto DOPO che tutte quelle
originali sono state incluse nella sequenza.
"""
from __future__ import annotations

import math
import random


class WMFullEpochSampler:
    def __init__(self, num_windows: int, *, seed: int, epoch: int,
                 world_size: int, batch_size_per_gpu: int,
                 gradient_accumulation_steps: int, max_steps: int | None = None):
        if min(num_windows, world_size, batch_size_per_gpu, gradient_accumulation_steps) < 1:
            raise ValueError("Dataset, world size, batch e accumulo devono essere positivi")
        self.num_windows = int(num_windows)
        self.global_microbatch = world_size * batch_size_per_gpu
        self.global_batch = self.global_microbatch * gradient_accumulation_steps
        self.full_steps = math.ceil(num_windows / self.global_batch)
        self.steps = self.full_steps if max_steps is None else int(max_steps)
        if not 1 <= self.steps <= self.full_steps:
            raise ValueError("max_steps fuori dalla durata dell'epoca")
        # Random locale: non modifica il RNG di Qwen/PyTorch usato per il training.
        rng = random.Random(seed + epoch)
        self.order = list(range(num_windows))
        rng.shuffle(self.order)
        self.padded = self.full_steps * self.global_batch - self.num_windows
        if self.padded:
            # Per dataset piccoli, ripetiamo ciclicamente l'ordine; per Mixture
            # (migliaia di finestre) non si verifica piu' di una volta.
            self.order.extend(self.order[i % num_windows] for i in range(self.padded))

    def __len__(self):
        return self.steps

    def __iter__(self):
        for index in range(self.steps):
            start = index * self.global_batch
            yield self.order[start:start + self.global_batch]
