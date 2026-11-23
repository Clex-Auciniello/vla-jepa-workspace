# VLA-JEPA — Esperimento 1: joint continued training su `mixture_training`

Questa versione sostituisce i precedenti package `joint_training` con **epoche reali** e checkpoint semplici su **due slot A/B**. Installare dalla radice di `vla-jepa-workspace`: i file finiscono in `src/joint_training/` e `slurm/joint_training.sbatch` senza sovrascrivere gli altri moduli del progetto.

## Scelte fissate

| Aspetto | Valore |
|---|---|
| Dati | `mixture_training` esistente, senza modificarlo |
| Checkpoint iniziale | `workspace/checkpoints/base` (VLA-JEPA completo, **già 7D**) |
| Risorse | 1 nodo, 4 GPU, 16 CPU, massimo Slurm `07:00:00` |
| Tempo applicativo per job | **410 minuti** dall'avvio di Python; stop dopo uno step completo e checkpoint |
| Per GPU | `batch_size_per_gpu: 4` |
| Per optimizer step | **16 robot joint + 16 WM-only = 32 finestre**, 2 backward e 1 `optimizer.step()` |
| Loss | `1.0 * (FM + 0.1 * WM_robot)` e `1.0 * WM_only`, senza ulteriore dimezzamento |
| Epoche | **Reali**: tutte le finestre di entrambi gli stream viste almeno una volta prima di avanzare |
| Stream di diversa lunghezza | Il piu' corto ricomincia dopo essere stato esaurito (reshuffle); gli ultimi batch possono richiedere poche ripetizioni |
| Sampling | Full coverage; niente probabilita' per sorgente e niente bilanciamento task |
| Seed | `1000` su **tutti** i rank Python/NumPy/Torch/CUDA; shuffle `1000 + epoch` (mai `+rank`) |
| Checkpoint | Ogni **500 optimizer step**, a **ogni fine epoca** e allo **stop temporale** |
| Slot | Solo `checkpoint_A` e `checkpoint_B`; il nuovo checkpoint sostituisce il piu' vecchio |
| Resume | Automatico dal checkpoint completo piu' recente; riparte dalla stessa epoca e dallo step successivo |
| Action head | Chunk 7, azioni 7D, `repeated_diffusion_steps: 8` |
| Normalizzazione | `VISUAL=IDENTITY`, `ACTION=MIN_MAX`, no clip, snap o binarizzazione del gripper |
| Video | Finestre da 8 frame, stride 5; nessuna finestra oltre i confini di un episodio |
| Causalita' | `causal_world_model_context=True`; V-JEPA2 congelato |
| Moduli addestrabili | Qwen3-VL + World Predictor + DiT |

Le finestre Exploration usano esclusivamente gli `start` in `window_prompts`. Merged, rollout e Plays usano stride 5 **piu'** l'ultima finestra allineata. Human usa `stride_only`. Nessun padding video/action. Le quattro task OOD `00/05/10/15` rimangono esclusi da train/validation. Nei PKL dei rollout la duplicazione terminale con action 7D zero deve essere gia' stata eseguita dal preparatore `mixture_training`.

### Significato preciso di un'epoca

Indicando con `Nj` le finestre robot joint e `Nw` quelle WM-only, con 4 GPU e 4 finestre/GPU per stream:

```
steps_joint = ceil(Nj / 16)
steps_wm    = ceil(Nw / 16)
steps_epoch = max(steps_joint, steps_wm)
```

I due stream sono mescolati separatamente e consumati interamente senza ripetizioni *prima* del nuovo ciclo. Se uno finisce per primo, si ricomincia da quello stream, dopo un nuovo shuffle, per mantenere 16+16 finestre ad ogni step. La nuova epoca inizia soltanto quando **entrambi** hanno avuto copertura totale. Un'epoca puo' durare piu' job Slurm: il checkpoint memorizza `next_epoch`, `step_in_epoch` e `global_step`; il sampler ricostruisce deterministicamente l'ordine e salta gli step gia' completati.

### Checkpointing e resume

Directory di training:

```
checkpoints/joint_training/exp1/
  checkpoint_A/
    metadata.json
    trainer_state.pt
    pretrained_model/
      config.json
      model.safetensors
      ...
  checkpoint_B/
    ...
  metrics.jsonl
```

Ogni checkpoint include modello, processor, optimizer, scheduler e RNG di ciascun rank. Il salvataggio costruisce una nuova directory temporanea completa prima di sostituire lo slot meno recente, mantenendo disponibile l'altro. All'avvio si carica automaticamente il checkpoint valido con `sequence` piu' elevata. Riavviare semplicemente lo stesso comando `sbatch` per proseguire. I job smoke usano uno spazio separato `checkpoints/joint_training/smoke`.

Il controllo dei 410 minuti avviene alla fine di ogni optimizer step: se il limite viene raggiunto, si salva anche se non sono passati 500 step. I 10 minuti di margine rispetto a Slurm riducono il rischio di interruzione del checkpoint ma non costituiscono una garanzia contro uno step/checkpoint eccezionalmente lungo.

## Installazione e comandi

```bash
cd /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
unzip -o /percorso/vla_jepa_joint_training_definitivo.zip -d .
mkdir -p logs  # IMPORTANTE: prima di sbatch, Slurm deve poter aprire i log

module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate vla_jepa_ddp
TRAINING_ROOT="/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training"
export PYTHONPATH="$PWD/src:$PWD:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"

# Preflight (CPU: verifica manifest, finestre, stats e OOD)
python -m joint_training.train --config src/joint_training/configs/joint_training.yaml --preflight-only

# Test dei dati e del sampler (CPU)
python -m unittest discover -s src/joint_training/tests -v

# Smoke DDP a quattro GPU: 1 optimizer step, validation breve e checkpoint isolato
sbatch --export=ALL,MODE=smoke slurm/joint_training.sbatch

# In un job separato, verifica resume dello smoke
sbatch --export=ALL,MODE=verify slurm/joint_training.sbatch

# Training di massimo 7 ore (interruzione a 410 minuti e salvataggio)
sbatch slurm/joint_training.sbatch

# Identico comando per riprendere dal checkpoint piu' recente
sbatch slurm/joint_training.sbatch
```

Lo `.sbatch` include il tuo account, QoS, esclusioni nodi, `--exclusive`, 4 GPU, 16 CPU, `srun torchrun` e l'ambiente Conda `vla_jepa_ddp`.

## Parametri ancora sperimentali

Gli LR `1e-5` (Qwen), `1e-4` (World Predictor), `1e-4` (DiT), warmup 500 e cosine a 10.000 optimizer step sono **provvisori**; non sono confermati uguali ai precedenti E1–E4. Lo scheduler continua a funzionare tra job Slurm, non si azzera ad ogni job/epoca. Se modifichi lo YAML dopo aver iniziato a salvare checkpoint, il controllo di `config_hash` puo' bloccare il resume: decidi gli iperparametri prima del primo training reale.

Il checkpoint `checkpoints/base` deve avere `config.json` e `model.safetensors`, con `action_dim=7`, `chunk_size=7`, `num_video_frames=8`, due viste WM e tutti e tre i moduli Qwen/World Predictor/Action Head. Un base DROID non adattato a 7D viene respinto esplicitamente; non vengono reinizializzati i pesi a insaputa dell'utente.

## Verifiche disponibili

I test CPU coprono indici dei PKL, Exploration, OOD, terminazione action dei rollout, batch, full-coverage con stream di dimensioni differenti, assenza di ripetizioni finche' possibile, seed/epoche e riproducibilita' del piano per il resume. Non dimostrano compatibilita' GPU/VRAM e non eseguono il forward/backward reale Qwen/DiT/V-JEPA2: esegui lo smoke DDP sul cluster prima delle sette ore.
