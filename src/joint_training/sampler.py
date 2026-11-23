"""Full-coverage sampler per training congiunto, deterministico per epoca.

Ogni epoca attraversa TUTTE le finestre di entrambi gli stream almeno una
volta. Ogni ciclo di uno stream esaurisce ciascun indice prima di ripeterlo;
lo stream piu' piccolo ricomincia con un nuovo shuffle se necessario.

Non bilancia task e non estrae sorgenti con probabilita'. La frequenza di
ciascuna sorgente nel primo ciclo e' naturalmente proporzionale al suo numero
di finestre. Ogni GPU usa lo STESSO seed 1000; seed+epoch serve solo a cambiare
l'ordine per epoca, MAI seed+rank. Tutti i rank ricostruiscono il medesimo
ordine globale e consumano porzioni disgiunte del microbatch.
"""
from __future__ import annotations

import math
import random


class _CompleteCycle:
    """Sequenza senza ripetizioni finche' tutti gli indici sono consumati."""

    def __init__(self, n: int, rng: random.Random):
        if n <= 0:
            raise ValueError("Stream senza finestre")
        self.n = int(n)
        self.rng = rng
        self.order: list[int] = []
        self.position = 0
        self.completed_cycles = 0
        self._reshuffle()

    def _reshuffle(self):
        self.order = list(range(self.n))
        self.rng.shuffle(self.order)
        self.position = 0

    def take(self, count: int) -> list[int]:
        result: list[int] = []
        while len(result) < count:
            if self.position == self.n:
                self.completed_cycles += 1
                self._reshuffle()
            remaining = min(count - len(result), self.n - self.position)
            result.extend(self.order[self.position:self.position + remaining])
            self.position += remaining
        return result


class JointEpochSampler:
    """Piano globale DDP: due microbatch-stream per ogni optimizer step.

    Epoca reale: ceil(N_joint/group_joint) contro ceil(N_wm/group_wm),
    prendendo il massimo. Al termine, entrambi gli stream sono stati percorsi
    completamente almeno una volta. Le ultime batch non divisibili sono
    completate con gli indici di un nuovo ciclo (sovracampionamento minimo).

    L'iterazione e' riproducibile da (seed, epoch). Il resume a meta' epoca
    puo' quindi ricostruire la sequenza e saltare i primi step gia' completati.
    """

    def __init__(self, joint, wm_only, *, seed: int, epoch: int,
                 world_size: int, batch_size_per_gpu: int,
                 joint_microbatches: int, wm_microbatches: int,
                 max_steps: int | None = None):
        if any(v <= 0 for v in (world_size, batch_size_per_gpu,
                                 joint_microbatches, wm_microbatches)):
            raise ValueError("Batch, world_size e microbatch devono essere positivi")
        if len(joint) == 0 or len(wm_only) == 0:
            raise ValueError("Entrambi gli stream devono contenere finestre")
        self.global_microbatch = world_size * batch_size_per_gpu
        self.joint_group_size = self.global_microbatch * joint_microbatches
        self.wm_group_size = self.global_microbatch * wm_microbatches
        self.steps_joint = math.ceil(len(joint) / self.joint_group_size)
        self.steps_wm = math.ceil(len(wm_only) / self.wm_group_size)
        self.full_epoch_steps = max(self.steps_joint, self.steps_wm)
        self.steps = self.full_epoch_steps if max_steps is None else int(max_steps)
        if not 1 <= self.steps <= self.full_epoch_steps:
            raise ValueError("max_steps deve essere compreso tra 1 e la durata dell'epoca")
        # Unico RNG dedicato al sampling, indipendente dal RNG globale di torch.
        # Identico sui quattro rank, senza variazioni per rank.
        rng = random.Random(seed + epoch)
        self.joint = _CompleteCycle(len(joint), rng)
        self.wm = _CompleteCycle(len(wm_only), rng)
        self.num_joint = len(joint)
        self.num_wm = len(wm_only)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield self.joint.take(self.joint_group_size), self.wm.take(self.wm_group_size)
